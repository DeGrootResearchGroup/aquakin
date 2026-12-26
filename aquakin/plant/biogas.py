"""The anaerobic digester's biogas, rebuilt from a solved plant.

A digester's gas is not a material stream between units: it is computed from
the digester's headspace state (an ADM1 digester's gas states, or a unit whose
own headspace vents biogas). :func:`digester_gas` gives its flow, partial
pressures and methane mass flow over a solution, per day.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from aquakin.core.gases import R_GAS
from aquakin.core.methanogens import has_methane_gas_phase
from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.integrate._common import native_time_factor
from aquakin.plant._constants import CH4_G_PER_MOL, PA_PER_BAR
from aquakin.plant.balance import unit_terms
from aquakin.plant.errors import NoDigesterError, UnknownUnitError, WiringError
from aquakin.plant.flow_setpoint import plant_influent_over_times
from aquakin.plant.metrics import time_average
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant
from aquakin.plant.units import (
    BiogasHeadspaceUnit,
    ProcessRateUnit,
    ReactionTemperatureUnit,
    StaticReactionTemperatureUnit,
    StaticTemperatureUnit,
)


@dataclass
class DigesterGas:
    """The anaerobic digester's biogas trajectory (the semantic ``digester_gas``
    stream -- a *derived* output computed from the ADM1 headspace state, not a
    material port).

    Attributes
    ----------
    t : jnp.ndarray
        Save times, shape ``(n_t,)``.
    Q : jnp.ndarray
        Total biogas flow ``Q_gas`` (m³/d), shape ``(n_t,)``, normalized to
        atmospheric pressure (the benchmark convention: the raw overpressure
        outflow ``k_P*(P_gas - P_atm)`` times ``P_gas/P_atm``).
    p_ch4, p_co2, p_h2 : jnp.ndarray
        CH₄ / CO₂ / H₂ partial pressures (bar), shape ``(n_t,)``.
    ch4 : jnp.ndarray
        CH₄ mass flow (kg CH₄/d), shape ``(n_t,)`` -- the OCI biogas credit.
    """

    t: jnp.ndarray
    Q: jnp.ndarray
    p_ch4: jnp.ndarray
    p_co2: jnp.ndarray
    p_h2: jnp.ndarray
    ch4: jnp.ndarray

    def methane_production(self) -> float:
        """Time-averaged CH₄ production (kg CH₄/d) over the solution window."""
        return float(time_average(self.ch4, self.t))


def is_digester(unit) -> bool:
    """Whether ``unit`` is an anaerobic digester: its headspace vents biogas
    (:class:`~aquakin.plant.units.BiogasHeadspaceUnit`), or it runs the
    reactions (:class:`~aquakin.plant.units.ProcessRateUnit`) of a model that
    carries methane in a gas phase of its own (ADM1 with its headspace states;
    :func:`~aquakin.core.methanogens.has_methane_gas_phase`).

    A unit that only passes such a model's stream on or stores it (a mixer, a
    splitter, a thickener, a storage tank) has the gas species in its model too,
    and is no digester.

    Parameters
    ----------
    unit : Unit

    Returns
    -------
    bool
    """
    if isinstance(unit, BiogasHeadspaceUnit):
        return True
    return isinstance(unit, ProcessRateUnit) and has_methane_gas_phase(unit.model)


def digester_names(plant) -> list[str]:
    """The names of the plant's anaerobic digesters, in the order it lists them.

    Each unit that is a digester (:func:`is_digester`) and whose biogas
    :func:`digester_gas` can read: from its own headspace, or from ADM1's
    headspace states, by name. A figure for the whole plant is the sum over
    these.

    Parameters
    ----------
    plant : Plant

    Returns
    -------
    list of str
        Empty for a plant without a digester.
    """
    return [
        name
        for name in plant.list_units()
        if is_digester(unit := plant.units[name])
        and (isinstance(unit, BiogasHeadspaceUnit) or "S_gas_ch4" in unit.model.species_index)
    ]


def digester_unit_name(plant, digester: str | None = None) -> str:
    """The name of the anaerobic digester a figure of one digester is for.

    Parameters
    ----------
    plant : Plant
        The plant.
    digester : str, optional
        The digester's unit name. It may be left out on a plant with one.

    Returns
    -------
    str
        The digester's unit name.

    Raises
    ------
    NoDigesterError
        If the plant has no digester.
    UnknownUnitError
        If the plant has no unit ``digester``.
    WiringError
        If that unit is no digester, or none is named on a plant with several.
    """
    names = digester_names(plant)
    if digester is not None and digester not in plant.units:
        raise UnknownUnitError(
            f"no unit {digester!r} in plant '{plant.name}'; its digesters are {names}"
        )
    if not names:
        raise NoDigesterError(
            "This plant has no anaerobic digester (no unit with a gas headspace), so "
            "it has no biogas. digester_gas() needs an ADM1DigesterUnit (as in a "
            "build_bsm2 plant) or a HeadspaceDigesterUnit."
        )
    if digester is None:
        if len(names) > 1:
            raise WiringError(
                f"plant '{plant.name}' has several digesters, {names}: name one, as in "
                f"digester_gas(solution, digester={names[0]!r})"
            )
        return names[0]
    if digester not in names:
        raise WiringError(f"unit {digester!r} is not a digester; the plant's are {names}")
    return digester


def digester_gas(plant, solution, params=None, *, digester: str | None = None) -> DigesterGas:
    """The digester biogas trajectory (flow, partial pressures, CH₄ mass flow).

    For an ADM1 digester, from its headspace states and gas parameters: the
    partial pressures give the biogas flow ``Q_gas = k_P·(P_gas − P_atm)`` and
    the CH₄ fraction, so ``CH4 = (p_ch4/P_gas)·P_atm·16/R_T · Q_gas`` (the BSM2
    evaluation formula). For a unit whose own headspace vents the biogas
    (:class:`~aquakin.plant.units.BiogasHeadspaceUnit`, such as
    :class:`~aquakin.plant.headspace.HeadspaceDigesterUnit`), the same quantities
    from the unit's :class:`~aquakin.plant.units.Biogas`, per day whatever the
    plant's time unit. Reached as ``plant.digester_gas(solution)``.

    Parameters
    ----------
    plant : Plant
    solution : PlantSolution
    params : array-like, optional
        The parameters the solve used. Default: the solution's own.
    digester : str, optional
        The digester's unit name, needed on a plant with several.

    Returns
    -------
    DigesterGas

    Raises
    ------
    NoDigesterError, UnknownUnitError, WiringError
        As :func:`digester_unit_name` raises.
    """
    name = digester_unit_name(plant, digester)
    plant = solved_plant(plant, solution)
    params_full = solution_parameters(plant, solution, params)
    plant._build_parameter_layout()
    p = plant._params_for_unit(name, params_full)
    if isinstance(plant.units[name], BiogasHeadspaceUnit):
        return _headspace_digester_gas(plant, solution, name, p)
    adm1 = plant.units[name].model

    def pv(pname):
        return float(p[adm1.parameters.index(pname)])

    T_ref = pv("T_ref_gas")
    R_T, p_h2o = _adm1_gas_constants_at(
        pv("R_T"), pv("p_h2o"), T_ref, _digester_T(plant, solution, name, params_full, T_ref)
    )
    P_atm, k_P = pv("P_atm"), pv("k_P")
    s_h2 = solution.C_named(name, "S_gas_h2")
    s_ch4 = solution.C_named(name, "S_gas_ch4")
    s_co2 = solution.C_named(name, "S_gas_co2")
    p_h2 = R_T / 16.0 * s_h2
    p_ch4 = R_T / 64.0 * s_ch4
    p_co2 = R_T * s_co2
    P_gas = p_h2 + p_ch4 + p_co2 + p_h2o
    # Headspace overpressure drives the raw outflow k_P*(P_gas - P_atm); this is
    # the flow the gas-phase ODE uses. The *reported* biogas flow is recalculated
    # to atmospheric pressure by the factor P_gas/P_atm, the benchmark
    # normalization (the BSM2 ADM1 reports q_gas*P_gas/P_atm as the gas flow, and
    # the methane-production / OCI credit is computed from it). Omitting the
    # normalization understates the biogas flow, and hence the methane production
    # and its OCI credit, by P_gas/P_atm (about 5% at the benchmark operating
    # point), while leaving the gas-phase concentrations unchanged.
    Q_gas = k_P * (P_gas - P_atm) * P_gas / P_atm  # m3/d, normalized to P_atm
    ch4_density = (p_ch4 / P_gas) * P_atm * CH4_G_PER_MOL / R_T  # kg CH4/m3
    return DigesterGas(
        t=solution.t, Q=Q_gas, p_ch4=p_ch4, p_co2=p_co2, p_h2=p_h2, ch4=ch4_density * Q_gas
    )


#: The van't Hoff enthalpy over R (K) of ADM1's water vapour pressure.
_ADM1_P_H2O_DH_OVER_R = 5290.0


def _digester_T(plant, solution, name: str, params_full, T_ref: float):
    """The digester's temperature in kelvin at each saved time: the one its
    ``rhs`` ran its kinetics at (its static ``T`` for the heated digester, the
    feed's for a tank that follows it), so the gas is reported at the
    temperature the headspace state evolved at; ``T_ref`` for a unit or model
    without one."""
    unit = plant.units[name]
    if isinstance(unit, StaticReactionTemperatureUnit):
        T = unit.static_reaction_temperature_K(plant._params_for_unit(name, params_full))
    elif isinstance(unit, ReactionTemperatureUnit):
        T = unit_terms(plant, solution, params_full, [name], _reaction_temperature)[name]
    else:
        T = None
    return T_ref if T is None else T


def _reaction_temperature(unit, t, state, inputs, signals, params):
    """A unit's kinetics temperature (:class:`~aquakin.plant.units.ReactionTemperatureUnit`)."""
    return unit.reaction_temperature_K(inputs, signals, params)


def _adm1_gas_constants_at(R_T, p_h2o, T_ref, T) -> tuple[float, float]:
    """ADM1's ``R_T`` and ``p_h2o`` (given at ``T_ref``, its ``T_ref_gas``) at ``T``.

    The same forms as the model's ``R_T_op`` and ``p_h2o_T`` expressions,
    ``R_T * T / T_ref`` and ``p_h2o * exp(5290 (1/T_ref - 1/T))``, so the
    reported biogas is the gas the model vents at that temperature.
    """
    shift = 1.0 / T_ref - 1.0 / T
    return R_T * (T / T_ref), p_h2o * jnp.exp(_ADM1_P_H2O_DH_OVER_R * shift)


def _headspace_digester_gas(plant, solution, name, unit_params) -> DigesterGas:
    """:func:`digester_gas` of a :class:`~aquakin.plant.units.BiogasHeadspaceUnit`,
    in the BSM2 convention: the flow normalized to the vent pressure, partial
    pressures in bar, and the CH₄ mass flow, all per day. ``unit_params`` is the
    unit's slice of the run's parameter vector."""
    unit = plant.units[name]
    gas = jax.vmap(lambda s: unit.biogas(s, unit_params))(jnp.asarray(solution.unit_state(name)))
    zero = jnp.zeros_like(gas.pressure)

    def bar(g):
        return gas.partial_pressures.get(g, zero) / PA_PER_BAR

    # The unit's flows are per its plant time unit; report per day.
    flow = gas.flow * per_day_factor(plant)
    # Moles of CH4 per m3 of headspace gas (ideal gas), times the vented flow.
    ch4 = flow * bar("CH4") * PA_PER_BAR / (R_GAS * gas.temperature) * CH4_G_PER_MOL / 1e3
    return DigesterGas(
        t=solution.t,
        Q=flow * gas.pressure / gas.vent_pressure,
        p_ch4=bar("CH4"),
        p_co2=bar("CO2"),
        p_h2=bar("H2"),
        ch4=ch4,
    )


def per_day_factor(plant) -> float:
    """The factor taking a rate per the plant's time unit to a rate per day.

    Parameters
    ----------
    plant : Plant
        The plant.

    Returns
    -------
    float
        1 on a plant in days, and on one with no time unit (no day to convert
        to); otherwise the number of the plant's time units in a day.
    """
    return 1.0 if plant.time_unit is None else native_time_factor(plant.time_unit, "d")


#: The temperature (°C) BSM2 heats its digester to, which the heating takes for
#: a digester whose model has no temperature.
BSM2_DIGESTER_T_C = 35.0


def digester_temperature_C(plant, params, digester: str | None = None) -> float:
    """The temperature (°C) an anaerobic digester is held at.

    Its static temperature (its ``T`` parameter) at ``params``; 35 °C, BSM2's,
    for a digester whose model has no temperature.

    Parameters
    ----------
    plant : Plant
        The plant.
    params : jnp.ndarray
        The plant's full parameter vector.
    digester : str, optional
        The digester's unit name, needed on a plant with several.

    Returns
    -------
    float

    Raises
    ------
    NoDigesterError, UnknownUnitError, WiringError
        As :func:`digester_unit_name` raises.
    """
    name = digester_unit_name(plant, digester)
    unit = plant.units[name]
    plant._build_parameter_layout()
    p = plant._params_for_unit(name, params)
    T = unit.static_temperature_K(p) if isinstance(unit, StaticTemperatureUnit) else None
    return BSM2_DIGESTER_T_C if T is None else float(T) - ZERO_CELSIUS


def digester_feed(plant, digester: str | None = None) -> str:
    """The ``"unit.port"`` that feeds an anaerobic digester.

    Parameters
    ----------
    plant : Plant
    digester : str, optional
        The digester's unit name, needed on a plant with several.

    Returns
    -------
    str

    Raises
    ------
    NoDigesterError, UnknownUnitError, WiringError
        As :func:`digester_unit_name` raises.
    ValueError
        If the digester is fed by other than one unit's outlet.
    """
    name = digester_unit_name(plant, digester)
    feed = _sole_feed(plant, name)
    if feed is None:
        raise ValueError(
            f"the digester {name!r} must be fed by one unit's outlet to evaluate its heating; "
            f"mix its feeds in a unit first"
        )
    return f"{feed.from_unit}.{feed.from_port}"


def _sole_feed(plant, name: str):
    """The connection that feeds the unit ``name``, ``None`` when it is fed by
    several or by an influent."""
    feeds = [c for c in plant.connections if c.to_unit == name]
    return feeds[0] if len(feeds) == 1 and feeds[0].from_unit is not None else None


def upstream_digester(plant, name: str) -> str | None:
    """The digester whose effluent alone feeds the digester ``name``.

    Parameters
    ----------
    plant : Plant
    name : str
        The fed digester's unit name.

    Returns
    -------
    str or None
        The first digester met going upstream from ``name`` through units with
        one feed each, or ``None`` when the feed is mixed from several or comes
        from outside.
    """
    digesters, seen = digester_names(plant), {name}
    feed = _sole_feed(plant, name)
    while feed is not None and feed.from_unit not in seen:
        if feed.from_unit in digesters:
            return feed.from_unit
        seen.add(feed.from_unit)
        feed = _sole_feed(plant, feed.from_unit)
    return None


def feeding_influent(plant, name: str) -> str | None:
    """The influent that alone feeds the unit ``name``, ``None`` when its feed
    is a unit's outlet or it has several."""
    feeds = [c for c in plant.connections if c.to_unit == name]
    return feeds[0].from_port if len(feeds) == 1 and feeds[0].from_unit is None else None


def digester_feed_flow(plant, solution, params, digester: str | None = None):
    """A digester feed's flow and temperature at each saved time.

    Parameters
    ----------
    plant : Plant
        A plant whose digester has one feed: a unit's outlet
        (:func:`digester_feed`) or an influent.
    solution : PlantSolution
    params : array-like
        The plant parameter vector the solve used.
    digester : str, optional
        The digester's unit name, needed on a plant with several.

    Returns
    -------
    Q : jnp.ndarray
        The flow, ``(n_t,)``, per the plant's time unit.
    T : jnp.ndarray or None
        The temperature (K), ``(n_t,)``, or ``None`` when the feed carries none.

    Raises
    ------
    NoDigesterError, UnknownUnitError, WiringError
        As :func:`digester_unit_name` raises.
    ValueError
        If the digester has more than one feed.
    """
    name = digester_unit_name(plant, digester)
    influent = feeding_influent(plant, name)
    if influent is not None:
        Q, _, T = plant_influent_over_times(plant, influent, solution.t_native, params)
        return Q, T
    feed = plant.stream(solution, digester_feed(plant, name), params)
    return feed.Q, feed.T


def digester_feed_temperature(
    plant, solution, params, default_C: float, digester: str | None = None
):
    """A digester feed's temperature (°C) at each saved time.

    Parameters
    ----------
    plant : Plant
        A plant whose digester has one feed (:func:`digester_feed_flow`).
    solution : PlantSolution
    params : array-like
        The plant parameter vector the solve used.
    default_C : float
        The temperature (°C) returned when the feed carries none.
    digester : str, optional
        The digester's unit name, needed on a plant with several.

    Returns
    -------
    jnp.ndarray or float
        ``(n_t,)``, or ``default_C`` when the feed carries no temperature.
    """
    _, T = digester_feed_flow(plant, solution, params, digester)
    return default_C if T is None else jnp.asarray(T) - ZERO_CELSIUS  # K -> °C
