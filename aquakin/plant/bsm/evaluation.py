"""BSM2 performance evaluation: EQI / OCI from a plant solution.

The generic metric kernels live in :mod:`aquakin.plant.metrics`; this module
wires them to a concrete BSM2 flowsheet (built by :func:`build_bsm2`). It
reconstructs the quantities the indices need from a solved
:class:`~aquakin.plant.plant.PlantSolution` -- the secondary-effluent stream,
the (possibly control-varying) aeration kLa of the aerated reactors, the pumped
recycle flows, and the wasted-sludge mass flow -- and returns the headline
**EQI** (effluent quality index) and **OCI** (operational cost index).

The aeration term reads the *actual* kLa over the run: for an open-loop plant
that is each aerated tank's fixed ``kla``; under closed-loop DO control
(``build_bsm2(do_control=True)``) it is the controller's manipulated signal,
recovered per saved state via :meth:`Plant.signals_at`. So evaluating an
open- and a closed-loop run side by side quantifies what the control buys.
With an ``aeration_system`` the blower energy and air flow are computed on the
clean-water kLa the blowers deliver (the standard transfer, before the tank's
``alpha`` and temperature factor), and the mixing threshold too, as the air
flow mixes the tank. The benchmark correlation ``AE = S_sat·V·kLa/1800`` is
computed on the delivered process kLa (``alpha`` and, when on, the temperature
factor included), because its 1.8 kg O₂/kWh is an empirical field efficiency.

**Conventions.** Both evaluators use the EQI weights of the updated BSM1
evaluation (Alex et al. 2008), which BSM2 also uses: ``B_TSS = 2``,
``B_COD = 1``, ``B_BOD = 2``, ``B_TKN = 30``, ``B_NO = 10``. The original BSM1
evaluation (Copp 2002) weights TKN and nitrate at 20 each. :func:`evaluate_bsm1`
reports the updated BSM1 OCI and :func:`evaluate_bsm2` the BSM2 OCI. See
:mod:`aquakin.plant.metrics` for the references.

OCI is the **full BSM2 index** (Gernaey et al. 2014): aeration + pumping (over
the whole pump set) + mixing energy + 3·sludge production + 3·external carbon −
6·methane production + max(0, heating − 7·methane). The methane credit and the
sludge-heating term are reconstructed from the ADM1 digester's gas-headspace
state and feed flow (see ``_methane_production`` / ``heating_energy``).
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp

from aquakin.core.gases import R_GAS
from aquakin.integrate._common import native_time_factor
from aquakin.plant._constants import CH4_G_PER_MOL, PA_PER_BAR
from aquakin.plant.aeration_system import blower_airflow_total, blower_energy
from aquakin.plant.balance import oxygen_transfer_history, unit_terms
from aquakin.plant.dosing import dose_flow_series
from aquakin.plant.errors import NoDigesterError
from aquakin.plant.metrics import (
    _EQI_WEIGHTS,
    _composition,
    aeration_energy,
    bsm2_oci_terms,
    carbon_mass,
    derived_BOD,
    derived_TSS,
    effluent_averages,
    effluent_quality_index,
    heating_energy,
    mixing_energy,
    operational_cost_index,
    operational_cost_index_bsm2,
    pumping_energy,
    pumping_energy_bsm2,
    time_average,
)
from aquakin.plant.sized import unit_volume
from aquakin.plant.units import BiogasHeadspaceUnit, ReagentDosingUnit

# Default BSM1 port names (as wired by build_bsm1).
_BSM1_EFFLUENT_PORT = "clarifier.overflow"
_BSM1_INTERNAL_RECYCLE_PORT = "tank5_split.internal_recycle"
_BSM1_RAS_PORT = "underflow_split.ras"
_BSM1_WASTE_PORT = "underflow_split.waste"

# Default BSM2 port names (as wired by build_bsm2).
_EFFLUENT_PORT = "settler.overflow"
_CARBON_UNIT = "external_carbon"
_DISPOSAL_PORT = "dewatering.underflow"
_INTERNAL_RECYCLE_PORT = "tank5_split.internal_recycle"
_RAS_PORT = "underflow_split.ras"
_WASTE_PORT = "underflow_split.waste"
_PRIMARY_UNDERFLOW_PORT = "primary.underflow"
_THICKENER_UNDERFLOW_PORT = "thickener.underflow"
_DO_SATURATION = 8.0  # gO2/m^3
_DIGESTER_FEED_PORT = "sludge_mix.out"
_DIGESTER_TARGET_T_C = 35.0  # digester operating temperature (BSM2)
_DIGESTER_FEED_T_C = 15.0  # default feed temperature when streams carry no T

# Units for the keys returned by effluent_averages (g/m³, currency-specific).
_EFFLUENT_UNITS = {
    "COD": "g COD/m³",
    "BOD": "g BOD/m³",
    "TSS": "g SS/m³",
    "TKN": "g N/m³",
    "SNH": "g N/m³",
    "SNO": "g N/m³",
}


def _render_eval_report(title, eqi, oci, oci_formula, terms, effluent, aerated_tanks, note):
    """Render a labeled, units-annotated EQI / OCI report.

    ``terms`` is a list of ``(label, value, unit, contribution)`` rows, where
    ``contribution`` is the term's signed addition to the OCI (``None`` for a row
    that enters the index non-linearly, whose contribution column is left blank).
    """
    width = max((len(lbl) for lbl, *_ in terms), default=0)
    lines = [
        title,
        "=" * len(title),
        f"  EQI  Effluent Quality Index = {eqi:14.1f}  kg poll.-units/d  (lower is better)",
        f"  OCI  Operational Cost Index = {oci:14.1f}  (weighted cost units)",
        "",
        f"  OCI = {oci_formula}",
        f"  {'term':<{width}}  {'value':>12}  {'unit':<9}  {'OCI +=':>12}",
    ]
    for lbl, val, unit, contrib in terms:
        c = "" if contrib is None else f"{contrib:12.1f}"
        lines.append(f"  {lbl:<{width}}  {val:12.1f}  {unit:<9}  {c:>12}")
    if effluent:
        lines += ["", "  Effluent quality (time/flow-weighted averages):"]
        for key, val in effluent.items():
            lines.append(f"    {key:<4} {val:9.2f}  {_EFFLUENT_UNITS.get(key, 'g/m³')}")
    if aerated_tanks:
        lines.append(f"  Aerated reactors counted: {', '.join(aerated_tanks)}")
    if note:
        lines.append("")
        lines += textwrap.wrap(
            note, width=76, initial_indent="  Note: ", subsequent_indent="        "
        )
    return "\n".join(lines)


# Display label + unit for each BSM2 OCI term key produced by
# ``aquakin.plant.metrics.bsm2_oci_terms``. The OCI *weights* live in that
# single-source function; this map is only presentation for ``report()``.
_OCI_TERM_LABELS = {
    "aeration": ("Aeration energy  AE", "kWh/d"),
    "pumping": ("Pumping energy   PE", "kWh/d"),
    "mixing": ("Mixing energy    ME", "kWh/d"),
    "sludge": ("Sludge prod.  (x3)", "kg TSS/d"),
    "carbon": ("Ext. carbon   (x3)", "kg COD/d"),
    "methane": ("Methane      (x-6)", "kg CH4/d"),
    "heating": ("Heating energy HE", "kWh/d"),
    "net_heating": ("  net heating (>=0)", "kWh/d"),
}


@dataclass
class BSM2Evaluation:
    """Headline BSM2 performance indices from a solved plant.

    ``str(eval)`` / :meth:`report` give a labeled, units-annotated breakdown of
    the EQI, the OCI and every component term (with its OCI contribution) plus
    the ``oci_note`` caveat; the raw fields below stay available for programmatic
    use.

    Attributes
    ----------
    eqi : float
        Effluent Quality Index (kg pollutant / day), lower is better, with the
        BSM2 weights (``B_TSS = 2``, ``B_COD = 1``, ``B_BOD = 2``,
        ``B_TKN = 30``, ``B_NO = 10``; Gernaey et al. 2014). A bypassed
        influent is scored with its own BOD₅ factor (0.65 instead of 0.25).
    oci : float
        Full BSM2 Operational Cost Index (Gernaey et al. 2014):
        ``AE + PE + ME + 3·sludge + 3·carbon − 6·methane + max(0, HE − 7·methane)``.
    aeration_energy : float
        Aeration energy AE (kWh/d).
    pumping_energy : float
        Pumping energy PE (kWh/d), over the full BSM2 pump set (AS internal
        recycle, RAS, wastage, and the primary / thickener / dewatering
        underflows).
    mixing_energy : float
        Mixing energy ME (kWh/d): mechanical mixing of the unaerated reactors and
        the digester.
    sludge_production : float
        Wasted-sludge TSS mass flow to disposal (kg TSS/d), time-averaged.
    carbon_mass : float
        External-carbon dose (kg COD/d), time-averaged.
    methane_production : float
        Digester methane production (kg CH₄/d) -- the OCI's biogas credit.
    heating_energy : float
        Digester sludge-heating energy HE (kWh/d).
    effluent : dict
        Time/flow-weighted average effluent concentrations (COD, BOD, TSS, TKN,
        SNH, SNO; g/m^3) from :func:`effluent_averages`.
    aerated_tanks : list[str]
        The reactors whose aeration was counted.
    air_flow : float or None
        Total blower air flow (m³/d, time-averaged) when an ``aeration_system``
        diffuser/blower design was supplied; ``None`` for the correlation default.
    oci_note : str
        Notes on the OCI computation.
    """

    eqi: float
    oci: float
    aeration_energy: float
    pumping_energy: float
    mixing_energy: float
    sludge_production: float
    carbon_mass: float
    methane_production: float
    heating_energy: float
    effluent: dict = field(default_factory=dict)
    aerated_tanks: list = field(default_factory=list)
    air_flow: float | None = None
    oci_note: str = (
        "Full BSM2 OCI (Gernaey et al. 2014): AE + PE + ME + 3*sludge + "
        "3*carbon - 6*methane + max(0, HE - 7*methane). Sludge production is the "
        "disposal TSS mass flow (plant TSS-inventory change neglected -- ~0 at "
        "steady state); the heating feed temperature defaults to 15 C unless "
        "supplied."
    )

    def total_energy(self) -> float:
        """Total electricity draw (kWh/d) = aeration + pumping + mixing -- the
        energy basis for the GHG and cost layers."""
        return self.aeration_energy + self.pumping_energy + self.mixing_energy

    def kpis(self) -> dict:
        """Headline performance KPIs for a scenario comparison table."""
        return {
            "EQI (kg/d)": self.eqi,
            "OCI": self.oci,
            "Energy (kWh/d)": self.total_energy(),
            "Sludge (kgTSS/d)": self.sludge_production,
            "Methane (kgCH4/d)": self.methane_production,
            "SNH (gN/m3)": self.effluent.get("SNH", float("nan")),
            "SNO (gN/m3)": self.effluent.get("SNO", float("nan")),
        }

    def report(self) -> str:
        """A labeled, units-annotated EQI / OCI breakdown (also ``str(eval)``).

        Shows each OCI term with its physical value, units, and signed
        contribution to the index, the effluent averages, and the ``oci_note``
        caveat -- so the headline numbers are not bare floats to misread against
        published values.
        """
        # The OCI contributions (and their weights) come from the single-source
        # `bsm2_oci_terms`; this method only maps each term key to its display
        # label + unit and inserts the blower air-flow row.
        terms = []
        for key, value, contrib in bsm2_oci_terms(
            self.aeration_energy,
            self.pumping_energy,
            self.mixing_energy,
            self.sludge_production,
            self.carbon_mass,
            self.methane_production,
            self.heating_energy,
        ):
            label, unit = _OCI_TERM_LABELS[key]
            if key == "aeration" and self.air_flow is not None:
                label = "Aeration energy  AE (blower)"
            terms.append((label, value, unit, contrib))
            if key == "aeration" and self.air_flow is not None:
                terms.append(("  air flow", self.air_flow, "m3/d", None))
        return _render_eval_report(
            "BSM2 performance indices",
            self.eqi,
            self.oci,
            "AE + PE + ME + 3*sludge + 3*carbon - 6*methane + max(0, HE - 7*methane)",
            terms,
            self.effluent,
            self.aerated_tanks,
            self.oci_note,
        )

    def __str__(self) -> str:
        return self.report()


def _as_reactors(plant) -> list:
    """The activated-sludge reactor CSTRs (anoxic and aerated), in plant order.

    Identified by the CSTR-only ``aeration`` attribute (the digester and other
    units lack it). All of them are mechanically mixed when unaerated, so the
    mixing-energy term needs the full set, not just the aerated tanks -- hence
    ``require_volume=False`` (an MBR-style reactor need not declare a volume).
    """
    return plant.activated_sludge_reactors(require_volume=False)


def _kla_history(plant, solution, params, tanks, *, process_water=False) -> jnp.ndarray:
    """Reconstruct each reactor's oxygen kLa at every saved time, ``(n_t, n_tanks)``.

    Each tank's kLa is its :meth:`~aquakin.plant.cstr.AerationUnit.oxygen_kla`,
    read on the oxygen species its own ``Aeration`` names (so a model calling
    oxygen ``SO2`` works as well as ASM1's ``SO``): 0 for an anoxic tank, the
    control signal times the tank's gain under DO control (via
    :meth:`Plant.signals_at`), otherwise the open-loop ``kLa``, read from the
    tank's ``kla`` parameter in ``params`` (the spec's ``kla`` when ``params``
    is ``None``). That is the
    clean-water kLa, the one the blowers deliver, on which the blower / air-flow
    formulas and the mixing threshold are defined; ``process_water=True``
    multiplies it by the tank's ``alpha`` (no temperature factor).
    """
    n_t = solution.t.shape[0]
    units = [plant.units[n] for n in tanks]
    params_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    unit_params = [plant._params_for_unit(n, params_full) for n in tanks]
    if not any(unit.required_signals for unit in units):
        # Every tank's kLa is fixed: one constant row, tiled over time.
        row = jnp.stack(
            [
                jnp.asarray(unit.oxygen_kla(process_water=process_water, params=p), dtype=float)
                for unit, p in zip(units, unit_params, strict=True)
            ]
        )
        return jnp.broadcast_to(row, (n_t, len(tanks)))

    # Closed-loop DO control: the manipulated kLa comes from the control signal,
    # reconstructed per saved state. vmap it over all times in one sweep instead
    # of a per-step Python call to signals_at.
    def _row(t_i, state_row):
        sig = plant.signals_at(t_i, state_row, params)
        return jnp.stack(
            [
                jnp.asarray(
                    unit.oxygen_kla(sig, process_water=process_water, params=p), dtype=float
                )
                for unit, p in zip(units, unit_params, strict=True)
            ]
        )

    return jax.vmap(_row)(jnp.asarray(solution.t_native), jnp.asarray(solution.state))


def _delivered_oxygen_kla_term(unit, t, state, inputs, signals, params):
    """A tank's delivered oxygen kLa, for :func:`~aquakin.plant.balance.unit_terms`."""
    return unit.delivered_oxygen_kla(inputs, signals, params)


def _delivered_kla_history(plant, solution, params, tanks) -> jnp.ndarray:
    """Each reactor's delivered (process) oxygen kLa at every saved time,
    ``(n_t, n_tanks)``: the clean-water kLa of :func:`_kla_history` times
    ``alpha`` and, for a tank with the aeration temperature correction on,
    ``kla_theta**(T - ref_T)`` at its operating temperature in the solve.

    Without a temperature-corrected tank the factor is ``alpha`` alone, so the
    history is ``_kla_history(..., process_water=True)``, which needs no stream
    reconstruction; otherwise each tank's operating temperature is rebuilt from
    the inputs the solve handed it (:func:`~aquakin.plant.balance.unit_terms`).
    """
    units = [plant.units[n] for n in tanks]
    if not any(unit.kla_temperature_corrected for unit in units):
        return _kla_history(plant, solution, params, tanks, process_water=True)
    params = plant.default_parameters() if params is None else params
    per_unit = unit_terms(plant, solution, params, list(tanks), _delivered_oxygen_kla_term)
    return jnp.stack([jnp.asarray(per_unit[n], dtype=float) for n in tanks], axis=1)


def _aeration_energy(plant, solution, params, t, reactors, aeration_system, do_saturation):
    """The aeration energy of ``reactors`` (kWh/d), the total air flow (m³/d,
    ``None`` without an ``aeration_system``), and their clean-water kLa history.

    With an :class:`~aquakin.plant.aeration_system.AerationSystem` the energy
    is the mechanistic blower energy, defined on the clean-water kLa (the
    standard transfer the air must deliver). Otherwise it is the benchmark
    correlation ``AE = S_sat·V·kLa/1800``, whose 1.8 kg O₂/kWh is an empirical
    field efficiency and so is applied to the delivered process kLa (``alpha``
    and the temperature factor included), never counting a tank's ``alpha``
    twice. The two coincide at the default ``alpha = 1`` without temperature
    correction.
    """
    kla_hist = _kla_history(plant, solution, params, reactors)
    volumes = jnp.asarray([float(unit_volume(plant, n, params)) for n in reactors])
    if aeration_system is not None:
        AE = blower_energy(t, kla_hist, volumes, aeration_system)
        air_flow = blower_airflow_total(t, kla_hist, volumes, aeration_system)
    else:
        delivered = _delivered_kla_history(plant, solution, params, reactors)
        AE = aeration_energy(t, delivered, volumes, saturation=do_saturation)
        air_flow = None
    return AE, air_flow, kla_hist


def _reconstruct(plant, solution, params_full, endpoints):
    """Reconstruct several output streams from the saved states.

    ``endpoints`` is a list of ``"unit.port"`` strings. Returns
    ``{endpoint: (Q (n_t,), C (n_t, n_species))}``. The whole output sweep is
    reconstructed once (resolving the flow + stream sweep per saved time) and
    cached on the solution by :meth:`Plant._cached_streams`, so the metric
    indices' ~8 streams and any later ``plant.stream`` call share one pass.
    """
    allstreams = plant._cached_streams(solution, params_full)
    return {ep: allstreams[plant._parse_endpoint(ep, role="source")] for ep in endpoints}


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


def _digester_unit_name(plant) -> str:
    """The name of the anaerobic digester: the first unit whose headspace vents
    biogas (:class:`~aquakin.plant.units.BiogasHeadspaceUnit`) or that runs an
    ADM1 model with its gas headspace states, or a clear error if the plant has
    none."""
    for name in plant.list_units():
        unit = plant.units[name]
        if isinstance(unit, BiogasHeadspaceUnit):
            return name
        net = getattr(unit, "model", None)
        if net is not None and "S_gas_ch4" in net.species_index:
            return name
    raise NoDigesterError(
        "This plant has no anaerobic digester (no unit with a gas headspace), so "
        "it has no biogas. digester_gas() needs an ADM1DigesterUnit (as in a "
        "build_bsm2 plant) or a HeadspaceDigesterUnit."
    )


def digester_gas(plant, solution, params=None) -> DigesterGas:
    """The digester biogas trajectory (flow, partial pressures, CH₄ mass flow).

    For an ADM1 digester, from its headspace states and gas parameters: the
    partial pressures give the biogas flow ``Q_gas = k_P·(P_gas − P_atm)`` and
    the CH₄ fraction, so ``CH4 = (p_ch4/P_gas)·P_atm·16/R_T · Q_gas`` (the BSM2
    evaluation formula). For a unit whose own headspace vents the biogas
    (:class:`~aquakin.plant.units.BiogasHeadspaceUnit`, such as
    :class:`~aquakin.plant.headspace.HeadspaceDigesterUnit`), the same quantities
    from the unit's :class:`~aquakin.plant.units.Biogas`, per day whatever the
    plant's time unit. Reached as ``plant.digester_gas(solution)``.
    """
    name = _digester_unit_name(plant)
    params_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    plant._build_parameter_layout()
    p = plant._params_for_unit(name, params_full)
    if isinstance(plant.units[name], BiogasHeadspaceUnit):
        return _headspace_digester_gas(plant, solution, name, p)
    adm1 = plant.units[name].model

    def pv(pname):
        return float(p[adm1.parameters.index(pname)])

    R_T, P_atm, k_P, p_h2o = pv("R_T"), pv("P_atm"), pv("k_P"), pv("p_h2o")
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
    flow = gas.flow * _per_day(plant)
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


def _methane_production(plant, solution, params_full) -> float:
    """Digester methane production (kg CH4/d), time-averaged (the OCI credit)."""
    return digester_gas(plant, solution, params_full).methane_production()


def _feed_temperature_C(plant, solution, params_full, default_C):
    """Digester-feed temperature (°C), per saved time, so ``heating_energy``
    time-averages it consistently with the feed flow (rather than using only the
    final instant). Falls back to ``default_C`` when the streams carry no
    temperature.

    Temperature presence is structural -- a temperature-agnostic influent leaves
    every stream ``T = None``, a temperature-carrying one leaves every stream with
    a ``T`` -- so a ``None`` at the final state means ``None`` throughout: the
    common (default BSM2) case returns the scalar default after one reconstruction
    and only a genuinely temperature-carrying run pays the per-step sweep."""
    final = plant.outputs_at(solution.t_native[-1], solution.state[-1], params_full)
    feed = final.get(("sludge_mix", "out"))
    if feed is None or feed.scalars.get("T") is None:
        return float(default_C)
    # T is structurally present (a temperature-carrying influent leaves every
    # stream with a T), so vmap the digester-feed temperature over all saved
    # times in one vectorised sweep rather than a per-step Python loop.
    ts = jnp.asarray(solution.t_native)

    def _feed_T(t_i, state_row):
        states = plant._split_state(state_row)
        outs, _ = plant._resolve_streams(t_i, states, params_full)
        return outs[("sludge_mix", "out")].scalars["T"]

    return jax.vmap(_feed_T)(ts, jnp.asarray(solution.state)) - 273.15  # K -> C


def _bypass_bod_correction(t, eqi_flat, Qt, Ct, Qb, Cb, model, f_P):
    """Re-weight the effluent BOD for an influent-bypass plant (pure array math).

    BSM2 scores the BOD of *bypassed* (untreated) flow at the raw-sewage 0.65
    BOD5/BODu coefficient rather than the 0.25 used for treated effluent. Given
    the treated (``Qt``, ``Ct``) and bypassed (``Qb``, ``Cb``) component streams
    and the flat-weight EQI, return the corrected ``(eqi, bod_average)``.
    ``derived_BOD`` is linear, so the flat-weight EQI already carries
    ``0.25·(base_t·Qt + base_b·Qb)``; this adds the extra ``(0.65 − 0.25)`` weight
    on the bypass BOD load. No solve -- exercised directly in the fast tests.
    """
    base_t = derived_BOD(Ct, model, f_P=f_P) / 0.25  # SS+XS+(1-fP)(XBH+XBA)
    base_b = derived_BOD(Cb, model, f_P=f_P) / 0.25
    bod_load = time_average(0.25 * base_t * Qt, t) + time_average(0.65 * base_b * Qb, t)
    total_flow = time_average(Qt + Qb, t)
    bod_average = float(bod_load / total_flow)
    eqi = eqi_flat + float(
        _EQI_WEIGHTS["BOD"] * (0.65 - 0.25) * time_average(base_b * Qb, t) * 1e-3
    )
    return eqi, bod_average


def _external_carbon_load(plant, solution, t, params_full, model) -> float:
    """External-carbon dose (kg COD/d, time-averaged): the dose flow times the
    reagent's readily-biodegradable (SS) concentration. 0 when the plant has no
    ``external_carbon`` dosing unit. Fixed dose -> constant flow over the window;
    feedback dose -> the (gain-scaled) controller signal reconstructed per saved
    state from the control bus."""
    carbon_unit = plant.units.get(_CARBON_UNIT)
    if not isinstance(carbon_unit, ReagentDosingUnit):
        return 0.0
    ss_idx = model.species_index["SS"]
    conc = float(carbon_unit.reagent.composition[ss_idx])
    Q_carbon = dose_flow_series(plant, _CARBON_UNIT, t, solution, params_full)
    return carbon_mass(t, Q_carbon, conc)


def evaluate_bsm2(
    plant,
    solution,
    params: jnp.ndarray | None = None,
    *,
    effluent_port: str | None = None,
    disposal_port: str = _DISPOSAL_PORT,
    internal_recycle_port: str = _INTERNAL_RECYCLE_PORT,
    ras_port: str = _RAS_PORT,
    waste_port: str = _WASTE_PORT,
    do_saturation: float = _DO_SATURATION,
    digester_feed_T_C: float = _DIGESTER_FEED_T_C,
    aeration_system=None,
) -> BSM2Evaluation:
    """Compute the BSM2 performance indices from a solved plant.

    The EQI uses the BSM2 weights (``B_TSS = 2``, ``B_COD = 1``, ``B_BOD = 2``,
    ``B_TKN = 30``, ``B_NO = 10``), the same as the updated BSM1 evaluation, and
    the OCI is the full BSM2 index (Gernaey et al. 2014); see
    :class:`BSM2Evaluation`.

    Parameters
    ----------
    plant : Plant
        A BSM2 plant from :func:`build_bsm2` (open- or closed-loop).
    solution : PlantSolution
        A solution from ``plant.solve`` over the evaluation window. Use a fine
        enough ``t_eval`` to resolve the influent dynamics; the indices are
        trapezoidal time-integrals over the saved points.
    params : jnp.ndarray, optional
        The plant parameters used for the run (defaults to the plant defaults).
    effluent_port : str, optional
        Final-effluent stream to score. Defaults to ``"effluent_mix.out"`` when
        the plant has an influent bypass (the combined treated + bypassed flow),
        else ``"settler.overflow"``.
    disposal_port, internal_recycle_port, ras_port, waste_port : str, optional
        Stream endpoints to reconstruct; the defaults match ``build_bsm2``.
    do_saturation : float, optional
        DO saturation used in the aeration-energy formula (gO2/m^3). This is the
        nominal saturation by BSM2 convention; it is **not** temperature-adjusted
        even when the plant runs with ``do_temperature_correction`` (where the
        reactor's actual driving-force saturation is scaled by ``C_s(T)/C_s(ref)``).
        So the reported AE reflects the BSM2 definition, not the temperature-
        corrected oxygen transfer.
    digester_feed_T_C : float, optional
        Digester-feed temperature (°C) for the heating term, used only when the
        plant's streams carry no temperature (the default constant-influent BSM2
        is temperature-agnostic). Default 15.

    Returns
    -------
    BSM2Evaluation
        EQI, OCI and all component terms.
    """
    model = plant.units["tank1"].model
    params_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    # Composition (i_XB / i_XP / f_P) is read with the ASM1 model's *local*
    # param_index, so it must be sliced from the ASM1 block of the concatenated
    # plant vector -- not indexed into the full vector (which is correct only while
    # ASM1 sits at block offset 0).
    params_asm = plant._params_for_unit("tank1", params_full)
    t = solution.t

    # The final effluent is whatever the builder recorded on the plant (the
    # bypass combiner's outlet when an influent bypass is present, otherwise the
    # secondary overflow); fall back to detection for a plant with no recorded
    # endpoint.
    if effluent_port is None:
        effluent_port = getattr(plant, "effluent_endpoint", None) or (
            "effluent_mix.out" if "effluent_mix" in plant.units else _EFFLUENT_PORT
        )
    # Reconstruct every needed output stream in a single pass over the states.
    streams = _reconstruct(
        plant,
        solution,
        params_full,
        [
            effluent_port,
            disposal_port,
            internal_recycle_port,
            ras_port,
            waste_port,
            _PRIMARY_UNDERFLOW_PORT,
            _THICKENER_UNDERFLOW_PORT,
            _DIGESTER_FEED_PORT,
        ],
    )

    # ----- Effluent quality. -----
    eff_Q, eff_C = streams[effluent_port]
    eqi = effluent_quality_index(t, eff_C, eff_Q, model, params=params_asm)
    averages = effluent_averages(t, eff_C, eff_Q, model, params=params_asm)

    # BSM2 weights the BOD of *bypassed* (untreated) flow at the raw-sewage 0.65
    # BOD5/BODu coefficient rather than the 0.25 applied to treated effluent. When
    # an influent bypass
    # is present the scored effluent is the treated + bypassed mix, so the flat
    # 0.25-coefficient BOD that effluent_averages returns understates it. Redo the
    # BOD average as the load-weighted split over the two component streams; this
    # branch is inert without a bypass (the validated no-bypass path is untouched).
    if "effluent_mix" in plant.units:
        # The two source streams feeding the bypass combiner: the treated
        # secondary-clarifier overflow and the diverted raw influent. The BOD
        # re-weighting itself is the pure `_bypass_bod_correction` (fast-tested).
        comp = _reconstruct(plant, solution, params_full, [_EFFLUENT_PORT, "bypass_split.bypass"])
        Qt, Ct = comp[_EFFLUENT_PORT]
        Qb, Cb = comp["bypass_split.bypass"]
        _, _, f_P = _composition(model, params_asm)
        eqi, bod_average = _bypass_bod_correction(t, eqi, Qt, Ct, Qb, Cb, model, f_P)
        averages = {**averages, "BOD": bod_average}

    # ----- Aeration + mixing energy (actual kLa over the run). Both span all AS
    # reactors: anoxic tanks add no aeration (kLa=0) but do need mixing. The
    # mixing threshold reads the clean-water kLa: the air flow mixes the tank.
    reactors = _as_reactors(plant)
    volumes = jnp.asarray([float(unit_volume(plant, n, params)) for n in reactors])
    AE, air_flow, kla_hist = _aeration_energy(
        plant, solution, params, t, reactors, aeration_system, do_saturation
    )
    V_digester = float(unit_volume(plant, "digester", params))
    ME = mixing_energy(t, kla_hist, volumes, V_digester)
    aerated = [reactors[i] for i in range(len(reactors)) if float(jnp.max(kla_hist[:, i])) > 0.0]

    # ----- Pumping energy (the full BSM2 pump set). -----
    PE = pumping_energy_bsm2(
        t,
        {
            "internal": streams[internal_recycle_port][0],
            "ras": streams[ras_port][0],
            "wastage": streams[waste_port][0],
            "primary_underflow": streams[_PRIMARY_UNDERFLOW_PORT][0],
            "thickener_underflow": streams[_THICKENER_UNDERFLOW_PORT][0],
            "dewatering_underflow": streams[disposal_port][0],
        },
    )

    # ----- Sludge production (TSS mass flow leaving to disposal, kg/d). -----
    disp_Q, disp_C = streams[disposal_port]
    tss_mass_flow = derived_TSS(disp_C, model) * disp_Q * 1e-3
    sludge = float(time_average(tss_mass_flow, t))

    # ----- External-carbon dose (kg COD/d). -----
    carbon = _external_carbon_load(plant, solution, t, params_full, model)

    # ----- Digester methane credit + sludge-heating energy. -----
    methane = _methane_production(plant, solution, params_full)
    Q_feed = streams[_DIGESTER_FEED_PORT][0]
    T_feed = _feed_temperature_C(plant, solution, params_full, digester_feed_T_C)
    HE = heating_energy(t, Q_feed, T_feed, T_target_C=_DIGESTER_TARGET_T_C)

    oci = operational_cost_index_bsm2(AE, PE, ME, sludge, carbon, methane, HE)

    return BSM2Evaluation(
        eqi=eqi,
        oci=oci,
        aeration_energy=AE,
        pumping_energy=PE,
        mixing_energy=ME,
        sludge_production=sludge,
        carbon_mass=carbon,
        methane_production=methane,
        heating_energy=HE,
        effluent=averages,
        aerated_tanks=aerated,
        air_flow=air_flow,
    )


@dataclass
class BSM1Evaluation:
    """Headline BSM1 performance indices from a solved plant.

    ``str(eval)`` / :meth:`report` give a labeled, units-annotated breakdown of
    the EQI, the OCI and every component term plus the ``oci_note`` caveat; the
    raw fields below stay available for programmatic use.

    Attributes
    ----------
    eqi : float
        Effluent Quality Index (kg pollutant / day), lower is better, in the
        **updated** BSM1 convention (Alex et al. 2008): weights ``B_TSS = 2``,
        ``B_COD = 1``, ``B_BOD = 2``, ``B_TKN = 30``, ``B_NO = 10``. The original
        BSM1 convention (Copp 2002) weights TKN and nitrate at 20 each and gives
        a different value for the same effluent, so compare against the
        updated-convention reference values.
    oci : float
        BSM1 Operational Cost Index in the **updated** convention (Alex et al.
        2008): ``AE + PE + ME + 5·sludge``, with AE ``= S_sat·V·kLa / 1800`` and
        PE from the per-stream factors 0.004 / 0.008 / 0.05 kWh/m³ (internal
        recycle / RAS / wastage). The original-convention OCI uses an empirical
        quadratic in kLa for AE and 0.04 kWh/m³ for every pumped flow. The
        external-carbon term ``3·carbon`` is zero for the open-loop BSM1 and is
        not included.
    aeration_energy : float
        Aeration energy AE (kWh/d).
    pumping_energy : float
        Pumping energy PE (kWh/d): the internal recycle, RAS and wastage pumps.
    sludge_production : float
        Wasted-sludge TSS mass flow (kg TSS/d), time-averaged.
    mixing_energy : float
        Mixing energy ME (kWh/d): mechanical mixing of the unaerated reactors.
    effluent : dict
        Time/flow-weighted average effluent concentrations (COD, BOD, TSS, TKN,
        SNH, SNO; g/m^3) from :func:`effluent_averages`.
    aerated_tanks : list[str]
        The reactors whose aeration was counted.
    air_flow : float or None
        Total blower air flow (m³/d, time-averaged) when an ``aeration_system``
        diffuser/blower design was supplied; ``None`` for the correlation default.
    oci_note : str
        Notes on the OCI computation.
    """

    eqi: float
    oci: float
    aeration_energy: float
    pumping_energy: float
    sludge_production: float
    mixing_energy: float = 0.0
    effluent: dict = field(default_factory=dict)
    aerated_tanks: list = field(default_factory=list)
    air_flow: float | None = None
    oci_note: str = (
        "Updated BSM1 EQI and OCI (Alex et al. 2008): OCI = AE + PE + ME + "
        "5*sludge, where ME is the mechanical-mixing energy of the unaerated "
        "reactors. The original BSM1 indices (Copp 2002) differ in the EQI "
        "nitrogen weights and the AE and PE formulas. Sludge production is the "
        "wastage TSS mass flow (plant TSS-inventory change neglected -- ~0 at "
        "steady state)."
    )

    def total_energy(self) -> float:
        """Total electricity draw (kWh/d) = aeration + pumping + mixing -- the
        energy basis for the GHG and cost layers."""
        return self.aeration_energy + self.pumping_energy + self.mixing_energy

    def kpis(self) -> dict:
        """Headline performance KPIs for a scenario comparison table."""
        return {
            "EQI (kg/d)": self.eqi,
            "OCI": self.oci,
            "Energy (kWh/d)": self.total_energy(),
            "Sludge (kgTSS/d)": self.sludge_production,
            "SNH (gN/m3)": self.effluent.get("SNH", float("nan")),
            "SNO (gN/m3)": self.effluent.get("SNO", float("nan")),
        }

    def report(self) -> str:
        """A labeled, units-annotated EQI / OCI breakdown (also ``str(eval)``).

        Shows each OCI term with its value, units and signed contribution to the
        index, the effluent averages, and the ``oci_note`` caveat."""
        ae_label = (
            "Aeration energy  AE (blower)" if self.air_flow is not None else "Aeration energy  AE"
        )
        # (label, value, units, signed contribution to the index; None if it adds none)
        terms: list[tuple[str, float, str, float | None]] = [
            (ae_label, self.aeration_energy, "kWh/d", self.aeration_energy)
        ]
        if self.air_flow is not None:
            terms.append(("  air flow", self.air_flow, "m3/d", None))
        terms += [
            ("Pumping energy   PE", self.pumping_energy, "kWh/d", self.pumping_energy),
            ("Mixing energy    ME", self.mixing_energy, "kWh/d", self.mixing_energy),
            (
                "Sludge prod.  (x5)",
                self.sludge_production,
                "kg TSS/d",
                5.0 * self.sludge_production,
            ),
        ]
        return _render_eval_report(
            "BSM1 performance indices",
            self.eqi,
            self.oci,
            "AE + PE + ME + 5*sludge",
            terms,
            self.effluent,
            self.aerated_tanks,
            self.oci_note,
        )

    def __str__(self) -> str:
        return self.report()


def evaluate_bsm1(
    plant,
    solution,
    params: jnp.ndarray | None = None,
    *,
    effluent_port: str = _BSM1_EFFLUENT_PORT,
    internal_recycle_port: str = _BSM1_INTERNAL_RECYCLE_PORT,
    ras_port: str = _BSM1_RAS_PORT,
    waste_port: str = _BSM1_WASTE_PORT,
    do_saturation: float = _DO_SATURATION,
    aeration_system=None,
) -> BSM1Evaluation:
    """Compute the BSM1 performance indices from a solved plant.

    The indices follow the **updated** BSM1 evaluation (Alex et al. 2008): EQI
    weights ``B_TSS = 2``, ``B_COD = 1``, ``B_BOD = 2``, ``B_TKN = 30``,
    ``B_NO = 10``, and ``OCI = AE + PE + ME + 5·sludge`` with
    ``AE = S_sat·V·kLa / 1800`` and per-stream pumping factors. The original
    BSM1 evaluation (Copp 2002) uses ``B_TKN = B_NO = 20``, a quadratic kLa
    correlation for AE and a single 0.04 kWh/m³ pumping factor, so its EQI and
    OCI are not comparable with these. See :class:`BSM1Evaluation`.

    Parameters
    ----------
    plant : Plant
        A BSM1 plant from :func:`build_bsm1` (open- or closed-loop).
    solution : PlantSolution
        A solution from ``plant.solve`` over the evaluation window. Use a fine
        enough ``t_eval`` to resolve the influent dynamics; the indices are
        trapezoidal time-integrals over the saved points.
    params : jnp.ndarray, optional
        The plant parameters used for the run (defaults to the plant defaults).
    effluent_port : str, optional
        Final-effluent stream to score. Defaults to ``"clarifier.overflow"``.
    internal_recycle_port, ras_port, waste_port : str, optional
        Pumped-stream endpoints; the defaults match ``build_bsm1``.
    do_saturation : float, optional
        DO saturation used in the aeration-energy formula (gO2/m^3). This is the
        nominal saturation by BSM2 convention; it is **not** temperature-adjusted
        even when the plant runs with ``do_temperature_correction`` (where the
        reactor's actual driving-force saturation is scaled by ``C_s(T)/C_s(ref)``).
        So the reported AE reflects the BSM2 definition, not the temperature-
        corrected oxygen transfer.

    Returns
    -------
    BSM1Evaluation
        EQI, OCI and all component terms.
    """
    model = plant.units["tank1"].model
    params_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    # Composition is read with the ASM1 model's local param_index, so slice the
    # ASM1 block from the concatenated plant vector (see evaluate_bsm2).
    params_asm = plant._params_for_unit("tank1", params_full)
    t = solution.t

    # Reconstruct every needed output stream in a single pass over the states.
    streams = _reconstruct(
        plant,
        solution,
        params_full,
        [
            effluent_port,
            internal_recycle_port,
            ras_port,
            waste_port,
        ],
    )

    # ----- Effluent quality. -----
    eff_Q, eff_C = streams[effluent_port]
    eqi = effluent_quality_index(t, eff_C, eff_Q, model, params=params_asm)
    averages = effluent_averages(t, eff_C, eff_Q, model, params=params_asm)

    # ----- Aeration energy (actual kLa over the run; see _aeration_energy). -----
    reactors = _as_reactors(plant)
    volumes = jnp.asarray([float(unit_volume(plant, n, params)) for n in reactors])
    AE, air_flow, kla_hist = _aeration_energy(
        plant, solution, params, t, reactors, aeration_system, do_saturation
    )
    aerated = [reactors[i] for i in range(len(reactors)) if float(jnp.max(kla_hist[:, i])) > 0.0]

    # ----- Pumping energy (internal recycle + RAS + wastage). -----
    PE = pumping_energy(
        t,
        streams[internal_recycle_port][0],
        streams[ras_port][0],
        streams[waste_port][0],
    )

    # ----- Sludge production (TSS mass flow leaving via wastage, kg/d). -----
    waste_Q, waste_C = streams[waste_port]
    tss_mass_flow = derived_TSS(waste_C, model) * waste_Q * 1e-3
    sludge = float(time_average(tss_mass_flow, t))

    # ----- Mixing energy (mechanical mixing of the unaerated reactors). -----
    # BSM1 has no digester, so the digester mixing volume is zero.
    ME = mixing_energy(t, kla_hist, volumes, 0.0)

    oci = operational_cost_index(AE, PE, sludge, mixing=ME)

    return BSM1Evaluation(
        eqi=eqi,
        oci=oci,
        aeration_energy=AE,
        pumping_energy=PE,
        sludge_production=sludge,
        mixing_energy=ME,
        effluent=averages,
        aerated_tanks=aerated,
        air_flow=air_flow,
    )


# ---- GHG / carbon-footprint coupling ---------------------------------------

# The dissolved N₂O state name in the N₂O kinetic models (Pocquet 2016 form).
_N2O_SPECIES = "SN2O"


def direct_n2o_emission(
    plant,
    solution,
    params: jnp.ndarray | None = None,
    *,
    n2o_species: str = _N2O_SPECIES,
    kla_ratio: float | None = None,
) -> float:
    """Direct N₂O stripped from the activated-sludge reactors (kg N₂O-N/d).

    The activated-sludge model must track a dissolved nitrous-oxide state
    (``n2o_species``, default ``"SN2O"`` -- present in the N₂O kinetic models,
    e.g. ``asm3_2step_n2o``). N₂O is stripped at the aeration mass-transfer rate,
    so only the aerated reactors emit; this reconstructs each reactor's oxygen
    ``kLa`` (the same control-aware reconstruction ``evaluate_bsm2`` uses) and its
    dissolved N₂O trajectory, and time-averages the stripping flux
    (:func:`aquakin.plant.ghg.stripped_n2o`).

    When a reactor strips the gas inside the solve (``Aeration(stripped=
    {"SN2O": ratio})``) and ``kla_ratio`` is not given, its flux is the transfer
    the solve integrated (the same term :meth:`Plant.mass_balance` counts),
    aeration temperature correction included, so the result is the emission the
    solve actually removed. Otherwise the gas stayed in the liquid during the
    solve, and this is a post-solve estimate of what aeration would strip, from
    the oxygen kLa in process water (times ``alpha``) without the temperature
    correction.

    If the model has no ``n2o_species`` state (the standard ASM1 BSM2 plant,
    which does not resolve N₂O), the direct N₂O emission is **0** -- the model has
    no nitrous oxide to strip. Use an N₂O-capable activated-sludge model to get
    a non-zero direct footprint.

    Parameters
    ----------
    plant : Plant
        A plant whose activated-sludge reactors carry ``n2o_species``.
    solution : PlantSolution
        A solved trajectory over the evaluation window.
    params : jnp.ndarray, optional
        Plant parameters used for the run (defaults to the plant defaults).
    n2o_species : str
        Dissolved N₂O-N state name (default ``"SN2O"``).
    kla_ratio : float, optional
        N₂O-to-O₂ mass-transfer-coefficient ratio. ``None`` (default) takes each
        reactor's in-solve ratio from its ``Aeration(stripped=...)``, or 1.0 for a
        reactor that does not strip the gas in the solve. A value overrides it
        for every reactor.

    Returns
    -------
    float
        Time-averaged stripped N₂O-N mass flow (kg N/d), whatever the plant's
        time unit; on a plant without one (``plant.time_unit`` is ``None``), kg N
        per unit of its clock.
    """
    reactors = _as_reactors(plant)
    # Reactors whose model resolves the dissolved N₂O state.
    n2o_reactors = [n for n in reactors if n2o_species in plant.units[n].model.species_index]
    if not n2o_reactors:
        return 0.0
    # The gas the solve stripped is read from the solve's own transfer term;
    # the rest is estimated from the oxygen kLa.
    in_solve = [
        n
        for n in n2o_reactors
        if kla_ratio is None and n2o_species in plant.units[n].stripped_gases
    ]
    estimated = [n for n in n2o_reactors if n not in in_solve]
    per_time_unit = _solved_n2o_emission(plant, solution, params, in_solve, n2o_species) + (
        _estimated_n2o_emission(plant, solution, params, estimated, n2o_species, kla_ratio)
    )
    # The transfers are rates per the plant's time unit; report per day.
    return per_time_unit * _per_day(plant)


def _per_day(plant) -> float:
    """The factor taking a rate per the plant's time unit to a rate per day:
    1 on a plant in days, and on one with no time unit (no day to convert to).
    """
    return 1.0 if plant.time_unit is None else native_time_factor(plant.time_unit, "d")


def _solved_n2o_emission(plant, solution, params, tanks, n2o_species) -> float:
    """Time-averaged N₂O-N (kg per plant time unit) the solve stripped from ``tanks``: minus each
    tank's in-solve transfer of ``n2o_species`` times its volume."""
    if not tanks:
        return 0.0
    transfers = oxygen_transfer_history(plant, solution, params, tanks)
    flux = 0.0  # g N per time unit, at each saved time
    for n in tanks:
        unit = plant.units[n]
        stripped = transfers[n][1][:, unit.model.species_index[n2o_species]]
        flux = flux - stripped * float(unit_volume(plant, n, params))
    return float(time_average(flux * 1e-3, solution.t))


def _estimated_n2o_emission(plant, solution, params, tanks, n2o_species, kla_ratio) -> float:
    """Time-averaged N₂O-N (kg per plant time unit) aeration would strip from ``tanks`` at
    ``kla_ratio`` (default 1.0) times the oxygen kLa in process water (times
    ``alpha``), toward each tank's in-solve saturation of the gas if it has one,
    else zero."""
    from aquakin.plant.ghg import stripped_n2o

    if not tanks:
        return 0.0
    kla_hist = _kla_history(plant, solution, params, tanks, process_water=True)
    volumes = jnp.asarray([float(unit_volume(plant, n, params)) for n in tanks])
    s_n2o = jnp.stack([solution.C_named(n, n2o_species) for n in tanks], axis=1)
    sats = []
    for n in tanks:
        unit = plant.units[n]
        in_solve = n2o_species in unit.stripped_gases
        sats.append(
            float(unit.saturation_vector[unit.model.species_index[n2o_species]])
            if in_solve
            else 0.0
        )
    ratio = 1.0 if kla_ratio is None else float(kla_ratio)
    return stripped_n2o(
        solution.t, kla_hist, s_n2o, volumes, kla_ratio=ratio, s_n2o_sat=jnp.asarray(sats)
    )
