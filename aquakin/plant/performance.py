"""How a solved plant performs: its effluent, energy and sludge, and whether
the effluent meets its limits.

:func:`evaluate_plant` reads any plant, not only a benchmark one. It finds what
it needs from the plant's own record (:func:`plant_roles`): the streams named
``effluent``, ``wastage``, ``ras`` and ``internal_recycle`` (or the plant's
``effluent_endpoint``), and its aerated tanks by type. What a plant does not
declare is left out of the evaluation and said in its ``notes``, never guessed.

The figures reuse the benchmark definitions of :mod:`aquakin.plant.metrics`:
aeration energy ``S_sat·V·kLa / 1800``, pumping energy with the per-stream
factors of the updated BSM1 evaluation, mixing energy for the unaerated tanks
and the digester, and, when asked, the EQI and OCI. Those two are benchmark
indices: they compare plants scored the same way, so they are reported only on
request.

A :class:`Limit` states a permit's condition on a stream's channel (a flow-
weighted mean over each period, a period's maximum, a percentile, a fraction
of time over a value, or a load); :func:`check_limit` evaluates one on a
series.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np

from aquakin.core.units import prettify_units
from aquakin.integrate._common import native_units_per_day
from aquakin.plant._constants import EPS_Q, per_day
from aquakin.plant.aeration_history import (
    DO_SATURATION,
    mixed_reactors,
    mixed_volumes,
    plant_aeration_energy,
)
from aquakin.plant.biogas import (
    digester_feed,
    digester_feed_temperature,
    digester_gas,
    digester_names,
    digester_temperature_C,
    upstream_digester,
)
from aquakin.plant.calibrate import PlantObservable
from aquakin.plant.cost import CostFactors, OperatingCost, operating_cost
from aquakin.plant.design import activated_sludge_effluent, main_influent, sludge_metrics
from aquakin.plant.dosing import dosed_cod
from aquakin.plant.flow_setpoint import plant_influent_over_times
from aquakin.plant.ghg import CarbonFootprint, carbon_footprint
from aquakin.plant.measures import (
    channel_name,
    channel_unit,
    is_measure_expression,
    measure_map,
)
from aquakin.plant.metrics import (
    BENCHMARK_NITROGEN,
    effluent_quality_index,
    heating_energy,
    mixing_energy,
    operational_cost_index,
    operational_cost_index_bsm2,
    pumping_energy_bsm2,
    time_average,
)
from aquakin.plant.n2o import counted_n2o
from aquakin.plant.oxygen_transferred import oxygen_transferred
from aquakin.plant.phase_switches import split_if_resolved
from aquakin.plant.readings import reading_weights
from aquakin.plant.saved.common import in_window
from aquakin.plant.saved.index import plant_units
from aquakin.plant.saved.statistics import in_celsius
from aquakin.plant.saved.writer import series_columns
from aquakin.plant.sized import unit_volume
from aquakin.plant.solids_check import solids_notes
from aquakin.plant.solids_held import solids_storage_change
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant
from aquakin.plant.units import CycleEventSource, FixedVolumeUnit, ReagentDosingUnit
from aquakin.utils.unit_convert import per_cubic_metre

if TYPE_CHECKING:
    from aquakin.plant.aeration_system import AerationSystem
    from aquakin.plant.boundary_flux import BoundaryFlux
    from aquakin.plant.plant import Plant
    from aquakin.plant.results import PlantSolution
    from aquakin.plant.streams import StreamSeries

#: The stream names that give a plant's streams their role in an evaluation.
ROLES = (
    "effluent",
    "wastage",
    "ras",
    "internal_recycle",
    "primary_sludge",
    "thickener_underflow",
    "disposal_sludge",
)

# The pumped roles, each with its key in the benchmark pumping factors
# (:func:`~aquakin.plant.metrics.pumping_energy_bsm2`). The disposal sludge is
# the dewatering underflow, pumped at that factor.
_PUMPED = {
    "internal_recycle": "internal",
    "ras": "ras",
    "wastage": "wastage",
    "primary_sludge": "primary_underflow",
    "thickener_underflow": "thickener_underflow",
    "disposal_sludge": "dewatering_underflow",
}

#: The effluent channels reported by default, where the model has them.
DEFAULT_CHANNELS = ("COD", "BOD", "TSS", "TKN", "NOx", "TN", "TP")

#: The unit of each figure an evaluation reports beside the effluent's (whose
#: channels carry their own), ``{section: {figure: unit}}``; ``{currency}``
#: stands for the operating cost's currency.
FIGURE_UNITS = {
    "energy": {
        "aeration": "kWh/d",
        "pumping": "kWh/d",
        "mixing": "kWh/d",
        "total": "kWh/d",
        "per_m3": "kWh/m³",
        "air_flow": "m³/d",
    },
    "oxygen": {"transferred": "kg_O2/d"},
    "sludge": {
        "production": "kg_TSS/d",
        "wasted": "kg_TSS/d",
        "storage_change": "kg_TSS/d",
        "SRT": "d",
        "HRT": "d",
        "FM_COD": "1/d",
        "MLSS": "g/m³",
    },
    "digester": {"methane": "kg_CH4/d", "heating": "kWh/d"},
    "dosing": {"carbon": "kg_COD/d"},
    "indices": {"EQI": "kg/d", "OCI": ""},
    "cost": {
        "energy_cost": "{currency}/d",
        "carbon_cost": "{currency}/d",
        "sludge_cost": "{currency}/d",
        "biogas_credit": "{currency}/d",
        "ghg_cost": "{currency}/d",
        "opex_per_day": "{currency}/d",
        "capex_per_day": "{currency}/d",
        "total_per_day": "{currency}/d",
        "annual_total": "{currency}/yr",
    },
    "carbon": {
        "direct_n2o": "kg_N/d",  # N₂O as nitrogen (kg N₂O-N/d), as CarbonFootprint holds it
        "energy_kwh": "kWh/d",
        "ch4_fugitive": "kg_CH4/d",
        "biogas_recovered_kwh": "kWh/d",
        "grid_factor": "kg_CO2e/kWh",
        "gwp_n2o": "",
        "gwp_ch4": "",
        "direct_n2o_co2e": "kg_CO2e/d",
        "energy_co2e": "kg_CO2e/d",
        "ch4_fugitive_co2e": "kg_CO2e/d",
        "biogas_credit_co2e": "kg_CO2e/d",
        "total_co2e": "kg_CO2e/d",
    },
}

#: The statistics a :class:`Limit` can state.
BASES = ("mean", "max", "percentile", "time_above", "load")

# The BOD channel: the benchmark BOD5 of the model's biodegradable COD
# (:func:`~aquakin.plant.metrics.derived_BOD`), not a measure expression.
_BOD = "BOD"


@dataclass(frozen=True)
class Limit:
    """A limit on a stream's channel, with the statistic a permit states.

    Attributes
    ----------
    stream : str
        The stream: a name the plant registers (``"effluent"``) or a
        ``"unit.port"``.
    channel : str
        What is limited: a measurement (``"TN"``, ``"TSS"``, ...), a species
        (``"SNH"``), ``"BOD"``, or a measure expression.
    max : float
        The limit, in the channel's unit (for ``time_above``, the value the
        channel must stay under). TSS and a species are in the model's own unit;
        COD, BOD, TKN, NOx, TN and TP are in ``g/m³`` whatever the model's. A
        load is per day whatever the plant's clock: in kg for a channel in
        ``g/m³`` or per litre, otherwise in the channel's own mass unit.
        :attr:`LimitResult.unit` says which.
    basis : str
        ``"mean"``: the flow-weighted mean over each ``period`` (over the whole
        window without one), the worst period counted; the flow ``Q``'s is its
        time average. ``"max"``: the largest
        period mean, or without a period the largest value. ``"percentile"``:
        the ``q``-th percentile of the values over time, each sample weighted
        by the time it stands for (of the period means with a period). ``"time_above"``: the fraction of the time the channel is
        over ``max``, which must not exceed ``allowed``. ``"load"``: the mean
        mass flow, ``Q·C``, over each period, the worst counted.
    period : float, optional
        The averaging period, in the solution's time unit (``30`` for a
        monthly limit on a plant clocked in days). Periods are counted from the
        start of the evaluation window; a trailing part period is left out
        unless the window is shorter than one period.
    q : float, optional
        The percentile, for ``basis="percentile"`` only (``95``).
    allowed : float
        The fraction of time allowed over ``max``, for ``basis="time_above"``
        only. Default 0.

    Raises
    ------
    ValueError
        If ``basis`` is not one of :data:`BASES`, ``q`` is missing or out of
        ``(0, 100]`` for a percentile or given for another basis, ``period``
        is not positive, or ``allowed`` is outside ``[0, 1)`` or given for a
        basis other than ``time_above``.
    """

    stream: str
    channel: str
    max: float
    basis: str = "mean"
    period: float | None = None
    q: float | None = None
    allowed: float = 0.0

    def __post_init__(self):
        if self.basis not in BASES:
            raise ValueError(f"basis must be one of {list(BASES)}, not {self.basis!r}")
        if self.basis == "percentile" and (self.q is None or not 0 < self.q <= 100):
            raise ValueError(f"a percentile limit needs q in (0, 100], not {self.q}")
        if self.basis != "percentile" and self.q is not None:
            raise ValueError(f"q is for a percentile limit, not a {self.basis} one")
        if self.period is not None and not self.period > 0:
            raise ValueError(f"period must be positive, not {self.period}")
        if self.basis == "time_above" and not 0 <= self.allowed < 1:
            raise ValueError(f"allowed must be in [0, 1), not {self.allowed}")
        if self.basis != "time_above" and self.allowed != 0:
            raise ValueError(f"allowed is for a time_above limit, not a {self.basis} one")

    @property
    def bound(self) -> float:
        """What the limit's statistic must not exceed, in the statistic's unit:
        ``allowed`` (a fraction of the time) for ``time_above``, else ``max``."""
        return self.allowed if self.basis == "time_above" else self.max


@dataclass(frozen=True)
class LimitResult:
    """How a series met one :class:`Limit`.

    Attributes
    ----------
    limit : Limit
    value : float or None
        The statistic the limit states: the worst period's mean or load, the
        maximum, the percentile, or the fraction of the discharge time over
        the limit. ``None`` when the stream never flows in the window: it
        discharged nothing to judge (#2083).
    unit : str
        The unit of ``value`` (``"fraction"`` for ``time_above``).
    passed : bool or None
        Whether ``value`` is within the limit; ``None``, neither met nor
        exceeded, when nothing was discharged. ``False`` for a concentration
        whose mean over a period is negative (:func:`negative_mean`): the
        figure is wrong, so it cannot show that the limit is met.
    margin : float or None
        How far within it: the limit (``allowed`` for ``time_above``) minus
        ``value``; negative when it is exceeded (positive for a negative
        concentration, which has not passed), ``None`` with no discharge.
    worst_start : float or None
        The start of the worst period (the time of the largest value for a
        ``max`` without a period); ``None`` for a percentile or a fraction.
    periods : int
        The number of whole periods counted; 0 when the window is shorter than
        one period and was taken whole, 1 without a period.
    time_over : float or None
        The fraction of the discharge time the channel (the mass flow, for a
        load) is over ``max``; ``None`` with no discharge.
    """

    limit: Limit
    value: float | None
    unit: str
    passed: bool | None
    margin: float | None
    worst_start: float | None
    periods: int
    time_over: float | None

    @property
    def discharged(self) -> bool:
        """Whether the stream flowed in the window, so the limit was judged."""
        return self.passed is not None


@dataclass(frozen=True)
class EvaluationSettings:
    """What :func:`evaluate_plant` reports.

    Attributes
    ----------
    channels : tuple of str
        The effluent channels averaged. A default channel the model cannot give
        (``TP`` of a model without phosphorus) is left out with a note; one
        named here otherwise raises.
    limits : tuple of Limit
        The limits checked.
    window : (float, float), optional
        The part of the solution evaluated, in its time unit (to leave out the
        start-up). Default: all of it.
    indices : bool
        Also report the benchmark EQI and OCI (updated BSM1 weights). Default
        ``False``.
    cost_factors : CostFactors, optional
        Prices; with them the operating cost is reported: the energy, the
        dosed carbon and the sludge at their prices, less the digester's
        methane at its value. With a ``ghg_price`` and a ``grid_factor`` it
        includes the charge on the carbon footprint.
    grid_factor : float, optional
        Grid carbon intensity (kg CO₂e/kWh); with it the carbon footprint is
        reported: the energy's, and that of the N₂O the tanks strip where their
        ``Aeration`` strips it (``direct_n2o`` is ``None`` where none is counted).
    do_saturation : float
        The dissolved-oxygen saturation of the aeration energy (g O₂/m³).
    roles : dict, optional
        ``{role: "unit.port"}`` used in place of the plant's named streams
        (:func:`plant_roles`), each role one of :data:`ROLES`. Default: the
        plant's.
    aeration_system : AerationSystem, optional
        A diffuser and blower design; with it the aeration energy is the
        blowers' and the air flow is reported. Default: the benchmark
        correlation.
    digester_feed_T_C : float
        The digester feed's temperature (°C) for its heating, used when the
        plant's streams carry no temperature. Default 15. The second of two
        digesters in series is then fed at the temperature of the first.
    digester_T_C : float or None
        The temperature every digester is heated to (°C). Default ``None``: each
        digester's own temperature (its ``T`` parameter at the run's
        parameters), else 35 °C, BSM2's, for a digester without one.
    """

    channels: tuple = DEFAULT_CHANNELS
    limits: tuple = ()
    window: tuple | None = None
    indices: bool = False
    cost_factors: CostFactors | None = None
    grid_factor: float | None = None
    do_saturation: float = DO_SATURATION
    roles: dict | None = None
    aeration_system: AerationSystem | None = None
    digester_feed_T_C: float = 15.0
    digester_T_C: float | None = None


#: The note of an evaluation whose averages cross a unit's phase switches.
UNRESOLVED_PHASES = (
    "averages: a unit switches phase between saved times that do not show each phase, so every "
    "average here is approximate; evaluate the solution of the solve itself, or save at least "
    "two times in each phase"
)


@dataclass
class PlantEvaluation:
    """A solved plant's performance (:func:`evaluate_plant`).

    Attributes
    ----------
    roles : dict
        ``{role: "unit.port"}`` of the streams found (:func:`plant_roles`).
    window : (float, float)
        The times evaluated, in ``time_unit``.
    time_unit : str or None
        The solution's time unit.
    effluent : dict
        ``{channel: {"mean", "unit", "load", "load_unit"}}``: the flow-weighted
        mean and the mean load of each effluent channel; for the flow ``Q``, its
        time average and no load (``None``).
    energy : dict
        ``aeration``, ``pumping``, ``mixing``, ``total`` (the electricity,
        kWh/d), ``per_m3`` (kWh/m³ of influent) and ``aerated_tanks``; with an
        ``aeration_system``, ``air_flow`` (m³/d).
    oxygen : dict
        ``transferred``: the oxygen aeration transfers into the plant's tanks
        (kg O₂/d), and ``by_tank``, the same for each aerated tank
        (:func:`~aquakin.plant.oxygen_transferred.oxygen_transferred`). Zero
        for a plant that aerates no tank; a note names an aerated tank that is
        left out, and the dict is empty when they all are.
    sludge : dict
        ``production`` (kg TSS/d), the sum of ``wasted`` (the solids in the
        ``disposal_sludge`` stream when the plant names one, else in the
        ``wastage``) and ``storage_change`` (the mean rate at which the solids
        held in the plant's units grow; negative when it loses solids, zero at
        a steady state), as the benchmark defines it; ``SRT`` and ``HRT`` (d),
        ``FM_COD`` (the influent COD load per kg of reactor solids, 1/d; COD
        rather than BOD, which not every model determines) and ``MLSS``
        (g/m³).
    digester : dict
        When the plant has an anaerobic digester: ``methane`` (kg CH₄/d) and
        ``heating`` (kWh/d of heat to bring its feed to ``digester_T_C``), each
        the sum over its digesters. A digester cooler than its feed needs no
        heating, and none is credited.
    dosing : dict
        ``carbon`` (kg COD/d): the COD the plant's dosing units add, when it
        has any.
    indices : dict
        ``EQI`` (kg/d) and ``OCI`` when asked for: with a digester the BSM2
        index (carbon, methane and heating counted), otherwise the BSM1 one.
    cost : OperatingCost or None
    carbon : CarbonFootprint or None
    compliance : list of LimitResult
    notes : list of str
        What was left out, and why.
    """

    roles: dict
    window: tuple
    time_unit: str | None
    effluent: dict = field(default_factory=dict)
    energy: dict = field(default_factory=dict)
    oxygen: dict = field(default_factory=dict)
    sludge: dict = field(default_factory=dict)
    digester: dict = field(default_factory=dict)
    dosing: dict = field(default_factory=dict)
    indices: dict = field(default_factory=dict)
    cost: OperatingCost | None = None
    carbon: CarbonFootprint | None = None
    compliance: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    @property
    def compliant(self) -> bool:
        """Whether every limit was met (``True`` with none). A limit on a
        stream that discharged nothing is neither met nor exceeded, and is
        not counted (:attr:`LimitResult.discharged`)."""
        return all(r.passed for r in self.compliance if r.discharged)

    def as_dict(self) -> dict:
        """The evaluation as plain data (floats, strings, lists, dicts), with
        ``units``: the unit of each figure reported outside the effluent
        (:data:`FIGURE_UNITS`), ``{section: {figure: unit}}``."""
        out = asdict(self)
        out["compliance"] = [_result_dict(r) for r in self.compliance]
        out["compliant"] = self.compliant
        out["units"] = self.units()
        return out

    def units(self) -> dict:
        """The unit of each figure reported outside the effluent, ``{section:
        {figure: unit}}``, for the sections and figures it holds."""
        currency = self.cost.currency if self.cost is not None else ""
        out = {}
        for section, units in FIGURE_UNITS.items():
            value = getattr(self, section)
            figures = (
                asdict(value)
                if isinstance(value, (OperatingCost, CarbonFootprint))
                else value or {}
            )
            found = {k: units[k].replace("{currency}", currency) for k in figures if k in units}
            if found:
                out[section] = found
        return out


def _result_dict(result: LimitResult) -> dict:
    """A :class:`LimitResult` as one flat record."""
    record = asdict(result)
    return {**record.pop("limit"), **record}


def plant_roles(plant, roles=None) -> dict[str, str]:
    """The streams that play a role in an evaluation, ``{role: "unit.port"}``.

    A role is a stream the plant registers under that name (:data:`ROLES`;
    ``plant.register_stream`` or a flowsheet's ``streams:``); the effluent
    falls back to the plant's ``effluent_endpoint``. A role the plant does not
    declare is absent.

    Parameters
    ----------
    plant : Plant
    roles : dict, optional
        ``{role: "unit.port"}`` to use instead of the plant's named streams.

    Returns
    -------
    dict

    Raises
    ------
    ValueError
        If ``roles`` names a role that is not one of :data:`ROLES`.
    """
    if roles is not None:
        unknown = sorted(set(roles) - set(ROLES))
        if unknown:
            raise ValueError(f"unknown evaluation roles {unknown}; the roles are {list(ROLES)}")
        return dict(roles)
    named = plant.list_streams()
    roles = {role: named[role] for role in ROLES if role in named}
    if "effluent" not in roles and plant.effluent_endpoint is not None:
        roles["effluent"] = plant.effluent_endpoint
    return roles


def missing_roles(plant) -> list[str]:
    """The roles an evaluation of an activated-sludge plant needs that it lacks.

    A plant with an activated-sludge reactor is evaluated on its ``effluent``
    and ``wastage`` streams (the effluent quality, the sludge production and
    age); one that names neither cannot report them. A plant without such a
    reactor needs neither.

    Parameters
    ----------
    plant : Plant

    Returns
    -------
    list of str
        ``"effluent"`` and / or ``"wastage"``, in that order; empty when the
        plant names both or has no activated-sludge reactor.
    """
    if not plant.activated_sludge_reactors(require_volume=False):
        return []
    roles = plant_roles(plant)
    return [role for role in ("effluent", "wastage") if role not in roles]


def evaluate_plant(plant, solution, params=None, settings=None) -> PlantEvaluation:
    """Evaluate a solved plant: its effluent, energy, sludge and limits.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution
        A solution of ``plant`` in time, or a steady state (one saved time,
        whose values are then the figures).
    params : array-like, optional
        The parameter vector it was solved with (default: the one the solution holds; another raises ``ValueError``; a
        kinetic-only vector is padded as a solve pads it).
    settings : EvaluationSettings, optional
        What to report; the defaults when omitted.

    Returns
    -------
    PlantEvaluation

    Raises
    ------
    ValueError
        If the ``window`` holds no saved time, a channel named in
        ``settings.channels`` or a limit cannot be measured on its stream,
        ``settings.roles`` names an unknown role, or a digester is fed by
        other than one unit's outlet.
    KeyError
        If a limit's stream is not one of the plant's.

    Examples
    --------
    >>> limits = (Limit("effluent", "TN", 10.0, period=30.0),)  # doctest: +SKIP
    >>> ev = evaluate_plant(plant, sol, settings=EvaluationSettings(limits=limits))  # doctest: +SKIP
    >>> ev.compliant, ev.energy["total"]  # doctest: +SKIP
    """
    settings = EvaluationSettings() if settings is None else settings
    plant = solved_plant(plant, solution)
    params = solution_parameters(plant, solution, params)
    windowed = _windowed(solution, settings.window)
    solution, resolved = split_if_resolved(plant, windowed)
    t = np.asarray(solution.t, dtype=float)
    ev = PlantEvaluation(
        plant_roles(plant, settings.roles), (float(t[0]), float(t[-1])), solution.time_unit
    )
    if not resolved:
        ev.notes.append(UNRESOLVED_PHASES)
    lookup = _solution_streams(plant, solution, params)
    run = _SolvedRun(plant, params, ev, t, lookup, solution.state, solution, windowed.boundary_flux)
    _effluent_and_limits(run, settings)
    if plant.time_unit in (None, "d"):
        ev.energy = _energy(run, settings)
        ev.digester = _digester(run, settings)
        ev.dosing = _dosing(run)
    else:
        # The digester and dosing figures are per day too, so they go with it.
        ev.notes.append(f"energy: the plant's clock is {plant.time_unit!r}; it needs days")
    ev.oxygen = _oxygen(run)
    ev.sludge = _sludge(run)
    return _indices_and_money(run, settings)


def evaluate_streams(
    plant, t, streams: Mapping, params=None, settings=None, time_unit=None
) -> PlantEvaluation:
    """Evaluate a plant's effluent and limits from its streams alone.

    The part of :func:`evaluate_plant` that needs only streams: the effluent,
    the limits and the EQI, computed as it computes them. The energy, the sludge
    and what depends on them (the OCI, the cost and carbon) need every unit's
    state, so they are left out with a note. A run that saved its streams but
    not its unit states (a study's ``states: none``) is evaluated this way.

    Parameters
    ----------
    plant : Plant
        The plant the streams came from.
    t : array-like
        The times of the streams, ``(n_t,)``.
    streams : mapping
        ``{name: StreamSeries}``, each keyed by its registered name or its
        ``"unit.port"``: the streams the roles and limits read.
    params : array-like, optional
        The parameter vector of the run (the plant's defaults if omitted).
    settings : EvaluationSettings, optional
    time_unit : str, optional
        The unit of ``t`` (the window's and a limit's period's). Default: the
        plant's.

    Returns
    -------
    PlantEvaluation

    Raises
    ------
    KeyError
        If a stream the effluent or a limit reads is not in ``streams``, or a
        channel cannot be measured on it.
    ValueError
        As :func:`evaluate_plant` raises.
    """
    settings = EvaluationSettings() if settings is None else settings
    params = plant._coerce_params(plant.default_parameters() if params is None else params)
    time_unit = plant.time_unit if time_unit is None else time_unit
    t, lookup = _windowed_streams(plant, t, streams, settings.window, time_unit)
    ev = PlantEvaluation(plant_roles(plant, settings.roles), (float(t[0]), float(t[-1])), time_unit)
    if any(isinstance(u, CycleEventSource) for u in plant.units.values()):
        ev.notes.append(UNRESOLVED_PHASES)  # the streams do not hold their value at a switch
    run = _Run(plant, params, ev, t, lookup, None)
    _effluent_and_limits(run, settings)
    ev.notes.append("energy and sludge: they need every unit's state, not only the streams")
    return _indices_and_money(run, settings)


def _effluent_and_limits(run: _Run, settings: EvaluationSettings) -> None:
    """The effluent's figures and each limit, into ``run.ev``."""
    if "effluent" in run.ev.roles:
        run.ev.effluent = _effluent(run, settings.channels)
    else:
        run.ev.notes.append("no effluent: name a stream 'effluent' or set the effluent endpoint")
    run.ev.compliance = [_check(run, limit) for limit in settings.limits]
    for result in run.ev.compliance:
        if not result.discharged:
            run.ev.notes.append(
                f"limit on {result.limit.stream} {channel_name(result.limit.channel)}: the "
                "stream did not flow in the window, so nothing was discharged to judge"
            )
    effluent = run.stream(run.ev.roles["effluent"]) if "effluent" in run.ev.roles else None
    solution = run.solution if isinstance(run, _SolvedRun) else None
    run.ev.notes += solids_notes(run.plant, run.t, effluent, solution)
    clock = run.plant.time_unit
    if clock not in (None, "d") and any(limit.basis == "load" for limit in settings.limits):
        run.ev.notes.append(
            f"limits: a load limit is read per day, not per the plant's clock ({clock!r})"
        )


def _indices_and_money(run: _Run, settings: EvaluationSettings) -> PlantEvaluation:
    """The indices, when asked for, and the cost and carbon; the evaluation."""
    if settings.indices:
        run.ev.indices = _indices(run)
    _money_and_carbon(run, settings)
    return run.ev


def streams_limit_inputs(
    plant, t, streams: Mapping, params, limit: Limit, window=None, time_unit=None
):
    """:func:`limit_inputs` from a plant's streams alone, as
    :func:`evaluate_streams` checks a limit.

    Parameters
    ----------
    plant : Plant
    t : array-like
        The times of the streams, ``(n_t,)``.
    streams : mapping
        ``{name: StreamSeries}``, as :func:`evaluate_streams` takes them.
    params : array-like
        The full parameter vector.
    limit : Limit
    window : (float, float), optional
    time_unit : str, optional
        The unit of ``t``.

    Returns
    -------
    t, Q, values, unit, load_scale
        As :func:`limit_inputs` returns them.

    Raises
    ------
    ValueError, KeyError
        As :func:`evaluate_streams` raises them.
    """
    t, lookup = _windowed_streams(plant, t, streams, window, time_unit)
    return _limit_series(plant, lookup, t, plant._coerce_params(params), limit)


def _windowed_streams(plant, t, streams: Mapping, window, time_unit) -> tuple:
    """The times in ``window`` and a lookup of ``streams`` cut to them."""
    t = np.asarray(t, dtype=float)
    keep = _window_mask(t, window, time_unit)
    return t[keep], stream_lookup(plant, {k: _cut(s, keep) for k, s in streams.items()})


def stream_lookup(plant, streams: Mapping) -> Callable[[str], StreamSeries]:
    """A lookup of ``streams`` by a registered name or a ``"unit.port"``,
    either finding a stream kept under the other, as :func:`evaluate_streams`
    reads them.

    Parameters
    ----------
    plant : Plant
    streams : mapping
        ``{name: StreamSeries}``, each keyed by its registered name or its
        ``"unit.port"``.

    Returns
    -------
    callable
        ``stream_of(name)``, which raises ``KeyError`` for a stream not in
        ``streams``.
    """

    def endpoint(name: str):
        return plant._parse_endpoint(plant.list_streams().get(name, name), role="source")

    by_endpoint = {endpoint(name): s for name, s in streams.items()}

    def stream_of(name: str):
        found = by_endpoint.get(endpoint(name))
        if found is None:
            raise KeyError(f"the stream {name!r} is not among those given ({sorted(streams)})")
        return found

    return stream_of


def _cut(series, keep):
    """A :class:`~aquakin.plant.streams.StreamSeries` at the times ``keep`` selects."""
    T = None if series.T is None else series.T[keep]
    org = None if series.org is None else series.org[keep]
    return replace(series, t=series.t[keep], Q=series.Q[keep], C=series.C[keep], T=T, org=org)


@dataclass(frozen=True)
class _Run:
    """What every part of an evaluation reads: the plant, the full parameter
    vector, the evaluation being filled, the (windowed) times and the stream
    lookup, with the plant's flat states at the times (``None`` where only the
    streams are known)."""

    plant: Plant
    params: jnp.ndarray
    ev: PlantEvaluation
    t: np.ndarray
    stream: Callable[[str], StreamSeries]
    states: jnp.ndarray | None


@dataclass(frozen=True)
class _SolvedRun(_Run):
    """A :class:`_Run` of a solution, which the parts that read unit states need.

    ``flux`` is what the solve integrated on its own steps over the window, ``None``
    without ``balance=True``.
    """

    solution: PlantSolution
    flux: BoundaryFlux | None = None


def _windowed(solution, window):
    """``solution`` cut to the times in ``window`` (whole without one)."""
    if window is None:
        return solution
    keep = _window_mask(np.asarray(solution.t, dtype=float), window, solution.time_unit)
    flux = solution.boundary_flux
    return replace(
        solution,
        t=solution.t[keep],
        state=solution.state[keep],
        boundary_flux=None if flux is None else flux.rows(keep),
    )


def _window_mask(t: np.ndarray, window, time_unit) -> np.ndarray:
    """Which of the times ``t`` are in ``window`` (all without one).

    Raises
    ------
    ValueError
        If the window holds none of them.
    """
    if window is None:
        return np.ones(t.shape, dtype=bool)
    keep = in_window(t, window)
    if not keep.any():
        raise ValueError(
            f"the window {tuple(window)} holds none of the solution's times "
            f"({t[0]:g} to {t[-1]:g} {time_unit or ''})".rstrip()
        )
    return keep


def channel_series(plant, solution, params, stream: str, channels) -> tuple:
    """A stream's flow and channels over a solution, with their units.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution
    params : array-like
        The full parameter vector.
    stream : str
        A registered stream name or a ``"unit.port"``.
    channels : sequence
        Measurements, species, ``"BOD"`` or measure expressions.

    Returns
    -------
    Q : numpy.ndarray
        The flow, ``(n_t,)``.
    values : dict
        ``{channel name: (n_t,) array}``; the temperature ``"T"`` in °C.
    units : dict
        ``{channel name: unit}``, ``""`` where it is not known.

    Raises
    ------
    KeyError
        If a channel cannot be measured on the stream's model.
    ValueError
        If ``"BOD"`` is asked of a model whose BOD is not determined.
    """
    return stream_channels(
        plant, _solution_streams(plant, solution, params), params, stream, channels, solution.state
    )


def _solution_streams(plant, solution, params) -> Callable[[str], StreamSeries]:
    """The stream lookup of a solution: ``plant.stream`` over it."""
    return lambda name: plant.stream(solution, name, params)


def stream_channels(plant, stream_of, params, stream: str, channels, states=None) -> tuple:
    """A stream's flow and channels, with their units, from a stream lookup.

    :func:`channel_series` over a solution; also over streams a run saved
    (:func:`evaluate_streams`), so both give a channel the same way.

    Parameters
    ----------
    plant : Plant
    stream_of : callable
        ``stream_of(name)``: the :class:`~aquakin.plant.streams.StreamSeries`
        of a stream (a registered name or a ``"unit.port"``).
    params : array-like
        The full parameter vector.
    stream : str
    channels : sequence
    states : array-like, optional
        The plant's flat state at the stream's times, as
        :func:`~aquakin.plant.saved.writer.series_columns` takes it.

    Returns
    -------
    Q, values, units
        As :func:`channel_series` returns them.

    Raises
    ------
    KeyError
        If a channel cannot be measured on the stream's model, or
        ``stream_of`` has no such stream.
    ValueError
        If ``"BOD"`` is asked of a model whose BOD is not determined, or a
        channel reads a unit's state and ``states`` is ``None``.
    """
    s = stream_of(stream)
    known, clock = plant_units(plant, [stream])
    known = known.get(stream, {})
    others = [c for c in channels if c != _BOD]
    values = {}
    if others:
        observable = PlantObservable(stream, tuple(others))
        columns = series_columns(plant, stream_of, [observable], params, states)
        names = [channel_name(c) for c in others]  # T in °C, as plant_units labels it
        columns = in_celsius("simulate", "measured", {"groups": {stream: names}}, columns)
        values = {
            channel_name(c): np.asarray(columns[f"{stream}.{channel_name(c)}"]) for c in others
        }
    if _BOD in channels:
        unit_params = plant._params_for_unit(source_unit(plant, stream), params)
        values[_BOD] = np.asarray(s.reading("BOD", params=unit_params))
    values = {channel_name(c): values[channel_name(c)] for c in channels}  # as asked
    units = {
        channel_name(c): known.get(channel_name(c)) or _sum_unit(s.model, c, clock)
        for c in channels
    }
    if _BOD in values:
        units[_BOD] = "g/m³"
    return np.asarray(s.Q, dtype=float), values, units


def _sum_unit(model, channel, clock: str | None) -> str:
    """The unit of a measure or measure expression, that its terms share; ``""``
    when they share none or it is not known."""
    if channel == _BOD:
        return ""
    try:
        return prettify_units(channel_unit(model, channel, clock))
    except (KeyError, ValueError):
        return ""


def source_unit(plant, stream: str) -> str:
    """The unit a stream (a registered name or a ``"unit.port"``) leaves.

    Parameters
    ----------
    plant : Plant
    stream : str

    Returns
    -------
    str
    """
    endpoint = plant.list_streams().get(stream, stream)
    return plant._parse_endpoint(endpoint, role="source")[0]


def _available(model, channels, notes) -> list:
    """The default ``channels`` the model can give; the rest noted."""
    kept = []
    for channel in channels:
        try:
            if channel == _BOD:
                reading_weights(model, "BODu")
            else:
                measure_map(model, [channel])
            ok = True
        except (KeyError, ValueError):
            ok = False
        if ok:
            kept.append(channel)
        else:
            notes.append(f"effluent {channel}: the model {model.name!r} does not give it")
    return kept


def _effluent(run: _Run, channels) -> dict:
    """The effluent's mean (:func:`_mean_of`) and mean load per channel."""
    stream = run.ev.roles["effluent"]
    model = run.stream(stream).model
    if tuple(channels) == DEFAULT_CHANNELS:
        channels = _available(model, channels, run.ev.notes)
    Q, values, units = stream_channels(
        run.plant, run.stream, run.params, stream, channels, run.states
    )
    clock = run.plant.time_unit
    out = {}
    for name, v in values.items():
        scale, load_unit = _load_unit(units[name], clock)
        out[name] = {
            "mean": _mean_of(name, run.t, Q, v),
            "unit": units[name],
            "load": None if name == FLOW else float(time_average(Q * v, run.t)) * scale,
            "load_unit": load_unit,
        }
    return out


#: The channel that is a stream's flow.
FLOW = "Q"


def _mean_of(channel: str, t, Q, values) -> float:
    """A channel's mean over ``t``: flow-weighted, as a composite sample measures
    a concentration; the flow's own is its time average (weighted by itself it
    would read high whenever it varies)."""
    if channel == FLOW:
        return float(time_average(values, t))
    flow = float(time_average(Q, t))
    return float(time_average(Q * values, t)) / (flow + EPS_Q)


def _load_unit(unit: str, clock: str | None) -> tuple[float, str]:
    """The scale from ``Q·C``, with ``Q`` per the plant's ``clock``, to a load per
    day, and the load's unit: a concentration in ``g…/m³``, or per another volume
    such as ``mg/L``, gives ``kg…/d``; one that is no concentration is left
    unscaled, without a unit."""
    factor, unit = per_cubic_metre(unit)
    if unit.endswith("/m³"):
        a_day = factor * native_units_per_day(clock)
        per = "/d" if clock else ""
        if unit.startswith("g"):
            return 1e-3 * a_day, f"kg{unit.removesuffix('/m³')[1:]}{per}"
        return a_day, f"{unit.removesuffix('/m³')}{per}"
    return 1.0, ""


def _role_flow(run: _Run, role: str):
    """The flow of a role's stream over the solution, zero without one."""
    if role not in run.ev.roles:
        return jnp.zeros(run.t.shape)
    return run.stream(run.ev.roles[role]).Q


def _energy(run: _SolvedRun, settings: EvaluationSettings) -> dict:
    """Aeration, pumping and mixing energy (kWh/d)."""
    plant, notes = run.plant, run.ev.notes
    reactors = mixed_reactors(plant)
    if not reactors:
        notes.append("energy: the plant has no activated-sludge reactor")
        return {}
    t = run.solution.t
    ae, air_flow, kla = plant_aeration_energy(
        plant,
        run.solution,
        run.params,
        t,
        reactors,
        settings.aeration_system,
        settings.do_saturation,
    )
    pumped = {key: _role_flow(run, role) for role, key in _PUMPED.items() if role in run.ev.roles}
    pe = pumping_energy_bsm2(t, pumped)
    missing = [r for r in ("internal_recycle", "ras", "wastage") if r not in run.ev.roles]
    if missing:
        notes.append(f"pumping energy: no stream named {missing}; counted as no flow")
    volumes = mixed_volumes(plant, run.solution, run.params, reactors)
    me = mixing_energy(t, kla, volumes, _digester_volume(plant, run.params))
    total = ae + pe + me
    influent = _influent_flow(run)
    out = {
        "aeration": ae,
        "pumping": pe,
        "mixing": me,
        "total": total,
        "per_m3": total / (influent + EPS_Q),
        "aerated_tanks": [n for i, n in enumerate(reactors) if float(jnp.max(kla[:, i])) > 0.0],
    }
    if air_flow is not None:
        out["air_flow"] = air_flow
    return out


def _oxygen(run: _SolvedRun) -> dict:
    """The oxygen transferred (kg O₂/d), in all and into each aerated tank."""
    rates, notes = oxygen_transferred(run.plant, run.solution, run.params)
    run.ev.notes.extend(notes)
    by_tank = {name: float(time_average(rate, run.solution.t)) for name, rate in rates.items()}
    if notes and not by_tank:  # every aerated tank was left out, so the total is not known
        return {}
    return {"transferred": sum(by_tank.values(), 0.0), "by_tank": by_tank}


def _digester(run: _SolvedRun, settings: EvaluationSettings) -> dict:
    """The methane production (kg CH₄/d) of the plant's digesters and the heat
    (kWh/d) that brings each one's feed to its temperature, when it has any."""
    names = digester_names(run.plant)
    if not names:
        return {}
    return {
        "methane": sum(
            digester_gas(run.plant, run.solution, run.params, digester=name).methane_production()
            for name in names
        ),
        "heating": sum(_digester_heating(run, settings, name) for name in names),
    }


def _digester_heating(run: _SolvedRun, settings: EvaluationSettings, name: str) -> float:
    """The heat (kWh/d) that brings one digester's feed to its temperature."""
    plant, solution, params = run.plant, run.solution, run.params

    def temperature(digester):
        if settings.digester_T_C is not None:
            return settings.digester_T_C
        return digester_temperature_C(plant, params, digester)

    feed = plant.stream(solution, digester_feed(plant, name), params)
    first = upstream_digester(plant, name) if feed.T is None else None
    if first is not None:
        default = temperature(first)
        run.ev.notes.append(
            f"digester heating: no stream temperature for the feed of {name!r}; taken as the "
            f"{default:g} °C of the digester {first!r}, whose effluent it is"
        )
    else:
        default = settings.digester_feed_T_C
    T = digester_feed_temperature(plant, solution, params, default, name)
    return heating_energy(solution.t, feed.Q, T, T_target_C=temperature(name))


def _dosing(run: _SolvedRun) -> dict:
    """The COD the dosing units add (kg COD/d), when the plant has any."""
    plant = run.plant
    if not any(isinstance(u, ReagentDosingUnit) for u in plant.units.values()):
        return {}
    try:
        return {"carbon": dosed_cod(plant, run.solution, run.solution.t, run.params)}
    except ValueError as err:
        run.ev.notes.append(f"dosing: {err}")
        return {}


def _digester_volume(plant, params) -> float:
    """The volume of the plant's anaerobic digesters at ``params``, which are
    always mixed (0 without one). An SBR digester has no fixed volume: it is
    mixed in the phases it stirs, as one of the plant's reactors."""
    fixed = [n for n in digester_names(plant) if isinstance(plant.units[n], FixedVolumeUnit)]
    return float(sum(unit_volume(plant, name, params) for name in fixed))


def _influent_flow(run: _SolvedRun) -> float:
    """The plant's mean total influent flow."""
    t_native = np.asarray(run.solution.t_native)
    total = np.zeros(t_native.shape)
    for name in run.plant.influents:
        Q = plant_influent_over_times(run.plant, name, t_native, run.params)[0]
        total = total + np.asarray(Q, dtype=float)
    return float(time_average(total, run.t))


def _sludge(run: _SolvedRun) -> dict:
    """Sludge production, and the sludge age, hydraulic retention and F:M."""
    roles = run.ev.roles
    source = next((r for r in ("disposal_sludge", "wastage") if r in roles), None)
    if source is None:
        run.ev.notes.append("sludge: name the streams 'wastage' and 'effluent' to report it")
        return {}
    wasted = _solids_flow(run, source)
    change = solids_storage_change(run.plant, run.solution, run.params)
    return {
        "production": wasted + change,
        "wasted": wasted,
        "storage_change": change,
        **_sludge_age(run),
    }


def _sludge_age(run: _SolvedRun) -> dict:
    """The sludge age, hydraulic retention, F:M and MLSS, where the plant
    declares what they need."""
    plant, roles, notes = run.plant, run.ev.roles, run.ev.notes
    if "wastage" not in roles or "effluent" not in roles:
        notes.append("sludge: name the streams 'wastage' and 'effluent' to report its age")
        return {}
    if not plant.activated_sludge_reactors(require_volume=True):
        notes.append("sludge: the plant has no activated-sludge reactor with a volume")
        return {}
    try:
        main_influent(plant)
    except ValueError:
        notes.append(
            f"sludge: the plant has influents {sorted(plant.influents)}; name the main one "
            f"'feed' to report the HRT and F:M against it"
        )
        return {}
    try:
        effluent = activated_sludge_effluent(plant, roles["effluent"], roles["wastage"])
    except ValueError as exc:
        # The rest of the message names an argument `evaluate` does not take.
        reason = str(exc).partition(";")[0]
        notes.append(
            f"sludge: {reason}; join the trains in a mixer of their own, ahead of the "
            "untreated stream, to report its age"
        )
        return {}
    m = sludge_metrics(
        plant,
        run.solution,
        run.params,
        effluent_port=effluent,
        waste_port=roles["wastage"],
        substrate="COD",
    )
    return {"SRT": m.SRT, "HRT": m.HRT, "FM_COD": m.FM, "MLSS": m.mlss}


def _solids_flow(run: _Run, role: str) -> float:
    """The mean TSS mass flow (kg/d) in a role's stream."""
    s = run.stream(run.ev.roles[role])
    flow = per_day(s.Q, run.plant.time_unit)  # m3/d
    return float(time_average(s.reading("TSS") * flow * 1e-3, run.t))


def _indices(run: _Run) -> dict:
    """The benchmark EQI and OCI, where the plant and its model allow them."""
    out = {}
    notes = run.ev.notes
    if "effluent" in run.ev.roles:
        stream = run.stream(run.ev.roles["effluent"])
        if set(stream.model.species_index) >= BENCHMARK_NITROGEN:
            unit = source_unit(run.plant, run.ev.roles["effluent"])
            unit_params = run.plant._params_for_unit(unit, run.params)
            out["EQI"] = effluent_quality_index(
                stream, params=unit_params, time_unit=run.plant.time_unit
            )
        else:
            notes.append(f"EQI: it is defined on ASM1's states, which {stream.model.name!r} lacks")
    energy, sludge = run.ev.energy, run.ev.sludge
    if energy and sludge:
        out["OCI"] = _oci(run.ev)
    else:
        notes.append("OCI: it needs the energy and the sludge production")
    return out


def _oci(ev: PlantEvaluation) -> float:
    """The operational cost index: BSM2's with a digester, else BSM1's."""
    energy, sludge = ev.energy, ev.sludge
    carbon = ev.dosing.get("carbon", 0.0)
    if "methane" not in ev.digester:
        if carbon:
            ev.notes.append("OCI: without a digester it is BSM1's, which does not count dosing")
        return operational_cost_index(
            energy["aeration"], energy["pumping"], sludge["production"], mixing=energy["mixing"]
        )
    return operational_cost_index_bsm2(
        energy["aeration"],
        energy["pumping"],
        energy["mixing"],
        sludge["production"],
        carbon,
        ev.digester["methane"],
        ev.digester["heating"],
    )


def _direct_n2o(run: _SolvedRun) -> tuple[float | None, str]:
    """The N₂O the plant's tanks strip (kg N₂O-N/d), ``None`` when none is
    counted, and then why."""
    aerated = run.ev.energy["aerated_tanks"]
    emission, reason, notes = counted_n2o(run.plant, run.solution, run.params, aerated, run.flux)
    run.ev.notes.extend(notes)
    return emission, reason


def _money_and_carbon(run: _Run, settings: EvaluationSettings) -> None:
    """The operating cost (the energy, the dosed carbon and the sludge, less
    the digester's methane) and the carbon footprint of the energy and of the N₂O
    stripped, when asked for."""
    ev = run.ev
    wanted = settings.cost_factors is not None or settings.grid_factor is not None
    if wanted and not ev.energy:
        ev.notes.append("cost and carbon: they need the energy")
        return
    if settings.grid_factor is not None:
        # The energy was reported, so this run has every unit's state.
        n2o, reason = _direct_n2o(cast(_SolvedRun, run))
        ev.carbon = replace(
            carbon_footprint(
                ev.energy["total"], grid_factor=settings.grid_factor, n2o_emission=n2o
            ),
            n2o_reason=reason,
        )
    if settings.cost_factors is not None:
        if settings.cost_factors.ghg_price and ev.carbon is None:
            ev.notes.append(
                "cost: no carbon charge is counted; its price (ghg_price) needs the grid's "
                "carbon intensity (grid_factor)"
            )
        ev.cost = operating_cost(
            energy_kwh_per_d=ev.energy["total"],
            carbon_kg_cod_per_d=ev.dosing.get("carbon", 0.0),
            # A hauler charges for what leaves, not for what the plant stores.
            sludge_kg_tss_per_d=ev.sludge.get("wasted", 0.0),
            methane_kg_per_d=ev.digester.get("methane", 0.0),
            factors=settings.cost_factors,
            co2e_per_d=None if ev.carbon is None else ev.carbon.total_co2e,
        )


def _check(run: _Run, limit: Limit) -> LimitResult:
    """One limit on the solution, noted when its concentration is negative."""
    t, Q, values, unit, scale = _limit_series(
        run.plant, run.stream, run.t, run.params, limit, run.states
    )
    periods = limit_periods(t, Q, values, limit, load_scale=scale)
    named = f"limit on {limit.stream} {channel_name(limit.channel)}"
    low = negative_mean(periods, limit)
    if low is not None:
        run.ev.notes.append(
            f"{named}: not counted as met, because its mean is "
            f"{f'{low:.4g} {unit}'.rstrip()} and a concentration cannot be negative"
        )
    sparse = sparse_periods(t, periods)
    if sparse:
        run.ev.notes.append(
            f"{named}: {sparse} of its {len(periods.bounds)} periods hold fewer than two saved "
            "times, so their means are drawn between saves outside them; save the solution "
            "at least twice a period"
        )
    return check_limit(t, Q, values, limit, unit, load_scale=scale)


def limit_inputs(plant, solution, params, limit: Limit, window=None) -> tuple:
    """What :func:`check_limit` is given for a limit on a solved plant, as
    :func:`evaluate_plant` gives it.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution
    params : array-like
        The full parameter vector.
    limit : Limit
    window : (float, float), optional
        Only the times in this window (as :class:`EvaluationSettings`' ``window``).

    Returns
    -------
    t, Q, values : numpy.ndarray
        The times, the stream's flow and the channel, ``(n_t,)`` each.
    unit : str
        The channel's unit, or the load's for a load limit.
    load_scale : float
        For a load limit, the factor from ``Q·C`` to the load's unit; 1 otherwise.

    Raises
    ------
    ValueError
        If the window holds no saved time, or a load limit is on a channel
        that is not a concentration.
    KeyError
        If the stream cannot give the channel.
    """
    plant = solved_plant(plant, solution)
    solution, _ = split_if_resolved(plant, _windowed(solution, window))
    t = np.asarray(solution.t, dtype=float)
    lookup = _solution_streams(plant, solution, params)
    return _limit_series(plant, lookup, t, params, limit, solution.state)


def _limit_series(plant, stream_of, t, params, limit: Limit, states=None) -> tuple:
    """:func:`limit_inputs` over a stream lookup at the times ``t``, with the
    plant's flat ``states`` there when they are known."""
    Q, values, units = stream_channels(
        plant, stream_of, params, limit.stream, [limit.channel], states
    )
    name = channel_name(limit.channel)
    unit, scale = units[name], 1.0
    if limit.basis == "load":
        scale, unit = _load_unit(unit, plant.time_unit)
        if not unit:
            raise ValueError(f"a load limit needs a concentration; {name} is in {units[name]!r}")
    return t, Q, values[name], unit, scale


@dataclass(frozen=True)
class LimitPeriods:
    """The series a :class:`Limit` judges, cut into its periods.

    Attributes
    ----------
    series : numpy.ndarray
        The channel, or for a load limit the mass flow ``Q·C`` in the load's
        unit, ``(n_t,)``.
    bounds : numpy.ndarray
        Each whole period's start and end from the first time, ``(n, 2)``
        (one row from the first time to the last without a period, or when
        the times are shorter than one).
    whole : bool
        Whether the times were taken whole because they are shorter than one
        period.
    means : numpy.ndarray
        Each period's mean over the whole period, its edges included:
        flow-weighted for a concentration, plain for a load and for the flow.
    flowing : numpy.ndarray
        Whether the stream flows in each period (its mean flow is above the
        division guard): a concentration's mean over a period without flow
        means nothing, and :func:`check_limit` leaves it out.
    """

    series: np.ndarray
    bounds: np.ndarray
    whole: bool
    means: np.ndarray
    flowing: np.ndarray


def limit_periods(t, Q, values, limit: Limit, *, load_scale=1.0) -> LimitPeriods:
    """The series a limit judges, its periods and each period's mean, as
    :func:`check_limit` counts them.

    Parameters
    ----------
    t, Q, values, limit, load_scale
        As :func:`check_limit` takes them.

    Returns
    -------
    LimitPeriods
    """
    t = np.asarray(t, dtype=float)
    Q = np.asarray(Q, dtype=float)
    series = np.asarray(values, dtype=float)
    if limit.basis == "load":
        series = Q * series * load_scale
    bounds, whole = _periods(t, limit.period)
    by_period = limit.period is not None and not whole
    weighted = limit.basis != "load" and channel_name(limit.channel) != FLOW
    means = _period_means(t, Q, series, bounds, flow_weighted=weighted, by_period=by_period)
    flow = _period_means(t, Q, Q, bounds, flow_weighted=False, by_period=by_period)
    return LimitPeriods(series, bounds, whole, means, flow > EPS_Q)


#: How far below zero a concentration's mean may be, as a fraction of its limit
#: (and at least 1e-6): the round-off of a solve, not a wrong figure.
_NEGATIVE_TOLERANCE = 1e-3


def negative_mean(periods: LimitPeriods, limit: Limit) -> float | None:
    """The lowest period mean of a concentration that is below zero.

    ``None`` when no mean is negative beyond a solve's round-off, and for a
    channel that is not a concentration: the flow, the temperature (in °C), and
    a measure expression, which can subtract.

    Parameters
    ----------
    periods : LimitPeriods
        The series the limit judges (:func:`limit_periods`).
    limit : Limit

    Returns
    -------
    float or None
        In the unit of the series: the channel's, or the load's.
    """
    channel = limit.channel
    if not isinstance(channel, str) or is_measure_expression(channel) or channel in ("Q", "T"):
        return None
    low = float(np.min(periods.means[periods.flowing], initial=np.inf))
    return low if low < -max(_NEGATIVE_TOLERANCE * abs(limit.max), 1e-6) else None


def sparse_periods(t, periods: LimitPeriods) -> int:
    """How many of a limit's periods hold fewer than two saved times.

    A period's mean is taken over the whole period, the series drawn straight
    between saves (:func:`limit_periods`). With fewer than two saves in it,
    edges included, that mean is mostly the line between saves outside it, not
    what the solution did inside (#2000).

    Parameters
    ----------
    t : array-like
        The saved times, ``(n_t,)``.
    periods : LimitPeriods
        The limit's periods (:func:`limit_periods`).

    Returns
    -------
    int
        The number of such periods.
    """
    t = np.asarray(t, dtype=float)
    starts, ends = periods.bounds[:, 0], periods.bounds[:, 1]
    # A save on an edge counts, whatever the rounding of the edge.
    slack = 1e-9 * (ends - starts)
    inside = np.searchsorted(t, ends + slack, side="right") - np.searchsorted(t, starts - slack)
    return int(np.count_nonzero(inside < 2))


def check_limit(t, Q, values, limit: Limit, unit: str = "", *, load_scale=1.0) -> LimitResult:
    """Check one limit on a series.

    Parameters
    ----------
    t : array-like
        The times, ``(n_t,)``, in the unit of ``limit.period``.
    Q : array-like
        The stream's flow, ``(n_t,)``.
    values : array-like
        The channel, ``(n_t,)``.
    limit : Limit
    unit : str
        The unit of ``value`` (the load's unit for a load limit).
    load_scale : float
        For a load limit: the factor from ``Q·C`` to the load's unit.

    Returns
    -------
    LimitResult
    """
    t = np.asarray(t, dtype=float)
    periods = limit_periods(t, Q, values, limit, load_scale=load_scale)
    series, bounds, whole = periods.series, periods.bounds, periods.whole
    # Only what is discharged is judged (#2083): a sample at no flow (an SBR's
    # outlet between decants, a closed bypass) reads a stream that is not
    # leaving, and a period without flow has no mean concentration (and a load
    # of 0, never the worst). A stream that never flows discharged nothing:
    # its limit is neither met nor exceeded.
    discharging = np.asarray(Q, dtype=float) > EPS_Q
    if not discharging.any():
        return LimitResult(
            limit=limit,
            value=None,
            unit="fraction" if limit.basis == "time_above" else unit,
            passed=None,
            margin=None,
            worst_start=None,
            periods=0 if whole else len(bounds),
            time_over=None,
        )
    counted = np.flatnonzero(periods.flowing)
    if limit.basis == "time_above":
        value, worst, unit = _fraction_over(t, series, limit.max, discharging), None, "fraction"
    elif limit.basis == "percentile":
        q = cast(float, limit.q)  # Limit refuses a percentile without q
        # Period means each stand for one equal period; samples for their spacing.
        if limit.period is None:
            value = _time_percentile(t, series, q, discharging)
        else:
            value = float(np.percentile(periods.means[counted], q))
        worst = None
    elif limit.basis == "max" and limit.period is None:
        i = int(np.argmax(np.where(discharging, series, -np.inf)))
        value, worst = float(series[i]), float(t[i])
    else:
        i = int(counted[np.argmax(periods.means[counted])])
        value, worst = float(periods.means[i]), float(bounds[i, 0])
    bound = limit.bound
    return LimitResult(
        limit=limit,
        value=value,
        unit=unit,
        passed=value <= bound and negative_mean(periods, limit) is None,
        margin=bound - value,
        worst_start=worst,
        periods=0 if whole else len(bounds),
        time_over=_fraction_over(t, series, limit.max, discharging),
    )


def _periods(t, period) -> tuple[np.ndarray, bool]:
    """The start and end of each whole ``period`` from ``t[0]``, ``(n, 2)``,
    and whether the window was taken whole instead (no period, or shorter than
    one)."""
    if period is None:
        return np.array([[t[0], t[-1]]]), False
    # A whole period count, robust to the rounding of a span that is an exact
    # multiple of the period (60 days of 30 computed as 1.9999999999).
    count = math.floor((t[-1] - t[0]) / period + 1e-9)
    if count == 0:
        return np.array([[t[0], t[-1]]]), True
    starts = t[0] + period * np.arange(count)
    return np.column_stack([starts, starts + period]), False


def _period_means(t, Q, series, bounds, *, flow_weighted: bool, by_period: bool) -> np.ndarray:
    """Each period's mean: flow-weighted (a concentration), or plain (a load,
    already a mass flow, or the flow itself).

    The whole window (``by_period`` false) is the trapezoid average of every
    save. A period is the same average over the period alone: the integral,
    between its edges, of the series the trapezoid rule integrates (linear
    between saves), so an edge without a save is interpolated and the periods
    add up to the whole window.
    """
    if not by_period:
        if not flow_weighted:
            return np.asarray([float(time_average(series, t))])
        flow, mass = float(time_average(Q, t)), float(time_average(Q * series, t))
        return np.asarray([mass / (flow + EPS_Q)])
    starts, ends = bounds[:, 0], bounds[:, 1]
    span = ends - starts

    def mean(y):
        return (_trapezoid_integral_to(t, y, ends) - _trapezoid_integral_to(t, y, starts)) / span

    if not flow_weighted:
        return mean(series)
    return mean(Q * series) / (mean(Q) + EPS_Q)


def _trapezoid_integral_to(t, y, x) -> np.ndarray:
    """The integral from ``t[0]`` to each ``x`` of ``y`` linear between the
    saves ``t`` (the series the trapezoid rule integrates); ``x`` within
    ``[t[0], t[-1]]`` up to rounding."""
    t, y = np.asarray(t, dtype=float), np.asarray(y, dtype=float)
    to_save = np.concatenate([[0.0], np.cumsum(np.diff(t) * (y[1:] + y[:-1]) / 2.0)])
    i = np.clip(np.searchsorted(t, x, side="right") - 1, 0, t.size - 2)
    at_x = np.interp(x, t, y)
    return to_save[i] + (x - t[i]) * (y[i] + at_x) / 2.0


def _time_percentile(t, series, q: float, counted) -> float:
    """The ``q``-th percentile of ``series`` over time, of the samples
    ``counted`` (a mask: those discharged).

    Each sample is weighted by the time it stands for (half the gap to each
    neighbour, the whole gap at either end), and the percentile interpolates
    between the sorted samples as :func:`numpy.percentile`'s default does, at
    the positions ``(S_k - w_k) / (S - w_last)`` of the cumulative weights. On
    an evenly spaced grid every weight is equal, so the result is
    :func:`numpy.percentile`'s; on an uneven one a burst of closely spaced
    samples counts for the time it covers, not for its number of samples.
    """
    series = np.asarray(series, dtype=float)
    if series.size == 1:
        return float(series[0])
    gaps = np.diff(t)
    weights = np.empty(series.size)
    weights[0], weights[-1] = gaps[0], gaps[-1]
    weights[1:-1] = 0.5 * (gaps[:-1] + gaps[1:])
    series, weights = series[counted], weights[counted]
    if series.size == 1:
        return float(series[0])
    order = np.argsort(series, kind="stable")
    values, w = series[order], weights[order]
    cumulative = np.cumsum(w)
    positions = (cumulative - w) / (cumulative[-1] - w[-1])
    return float(np.interp(q / 100.0, positions, values))


def _fraction_over(t, series, bound: float, counted) -> float:
    """The fraction of the time ``counted`` (the discharge, as a mask of the
    samples) that ``series`` is over ``bound``."""
    over = (series > bound) & counted
    return float(time_average(over.astype(float), t)) / float(
        time_average(counted.astype(float), t)
    )
