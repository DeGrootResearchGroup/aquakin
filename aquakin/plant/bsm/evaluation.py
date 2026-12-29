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

import jax.numpy as jnp

from aquakin.plant.aeration_history import (
    DO_SATURATION,
)
from aquakin.plant.colored import _downstream
from aquakin.plant.metrics import (
    _EQI_WEIGHTS,
    _composition,
    bsm2_oci_terms,
    effluent_averages,
    time_average,
    with_f_P,
)
from aquakin.plant.n2o import direct_n2o_emission as direct_n2o_emission
from aquakin.plant.performance import EvaluationSettings, evaluate_plant
from aquakin.plant.readings import BOD5_EFFLUENT_FACTOR, BOD5_RAW_FACTOR, reading
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.plant.solved_plant import solved_plant

# Default BSM1 port names (as wired by build_bsm1).
_BSM1_EFFLUENT_PORT = "clarifier.overflow"
_BSM1_INTERNAL_RECYCLE_PORT = "tank5_split.internal_recycle"
_BSM1_RAS_PORT = "underflow_split.ras"
_BSM1_WASTE_PORT = "underflow_split.waste"

# Default BSM2 port names (as wired by build_bsm2).
_EFFLUENT_PORT = "settler.overflow"
_COMBINED_EFFLUENT_PORT = "effluent_mix.out"  # with an influent bypass
_BYPASS_PORT = "bypass_split.bypass"
_DISPOSAL_PORT = "dewatering.underflow"
_INTERNAL_RECYCLE_PORT = "tank5_split.internal_recycle"
_RAS_PORT = "underflow_split.ras"
_WASTE_PORT = "underflow_split.waste"
_PRIMARY_UNDERFLOW_PORT = "primary.underflow"
_THICKENER_UNDERFLOW_PORT = "thickener.underflow"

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
        Sludge production (kg TSS/d): the TSS sent to disposal plus the change
        in the TSS the plant holds, over the evaluated time.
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
    sludge_storage_change : float
        The part of ``sludge_production`` that is the change in the TSS held
        (kg TSS/d), negative when the plant loses solids; the rest was wasted.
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
        "disposal TSS mass flow plus the change in the TSS the plant holds; the "
        "heating feed temperature defaults to 15 C unless "
        "supplied."
    )
    sludge_storage_change: float = 0.0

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


def _bypass_bod_correction(t, eqi_flat, Qt, Ct, Qb, Cb, model, f_P):
    """Re-weight the effluent BOD for an influent-bypass plant (pure array math).

    BSM2 scores the BOD of *bypassed* (untreated) flow at the raw-sewage 0.65
    BOD5/BODu coefficient rather than the 0.25 used for treated effluent. Given
    the treated (``Qt``, ``Ct``) and bypassed (``Qb``, ``Cb``) component streams
    and the flat-weight EQI, return the corrected ``(eqi, bod_average)``.
    The BOD reading is linear, so the flat-weight EQI already carries
    ``0.25·(base_t·Qt + base_b·Qb)``; this adds the extra ``(0.65 − 0.25)`` weight
    on the bypass BOD load. No solve -- exercised directly in the fast tests.
    """
    params = with_f_P(model, f_P)
    # The biodegradable COD, SS+XS+(1-fP)(XBH+XBA), in g/m3 as the weights are.
    base_t = reading(Ct, model, "BOD", params=params, bod_factor=1.0)
    base_b = reading(Cb, model, "BOD", params=params, bod_factor=1.0)
    bod_load = time_average(BOD5_EFFLUENT_FACTOR * base_t * Qt, t) + time_average(
        BOD5_RAW_FACTOR * base_b * Qb, t
    )
    total_flow = time_average(Qt + Qb, t)
    bod_average = float(bod_load / total_flow)
    eqi = eqi_flat + float(
        _EQI_WEIGHTS["BOD"]
        * (BOD5_RAW_FACTOR - BOD5_EFFLUENT_FACTOR)
        * time_average(base_b * Qb, t)
        * 1e-3
    )
    return eqi, bod_average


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
    do_saturation: float = DO_SATURATION,
    digester_feed_T_C: float = EvaluationSettings.digester_feed_T_C,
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
        The plant parameters used for the run (default: the one the solution holds; another raises ``ValueError``).
    effluent_port : str, optional
        Final-effluent stream to score. Defaults to ``"effluent_mix.out"`` when
        the plant has an influent bypass (the combined treated + bypassed flow),
        else ``"settler.overflow"``. The bypassed flow in the stream counts at the
        BOD of raw sewage; a stream without it, such as the treated overflow
        alone, is scored as treated effluent.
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
    plant = solved_plant(plant, solution)
    params_full = solution_parameters(plant, solution, params)
    if effluent_port is None:
        effluent_port = plant.effluent_endpoint or (
            _COMBINED_EFFLUENT_PORT if "effluent_mix" in plant.units else _EFFLUENT_PORT
        )
    roles = {
        "effluent": effluent_port,
        "internal_recycle": internal_recycle_port,
        "ras": ras_port,
        "wastage": waste_port,
        "primary_sludge": _PRIMARY_UNDERFLOW_PORT,
        "thickener_underflow": _THICKENER_UNDERFLOW_PORT,
        "disposal_sludge": disposal_port,
    }
    settings = EvaluationSettings(
        channels=(),
        indices=True,
        roles=roles,
        aeration_system=aeration_system,
        do_saturation=do_saturation,
        digester_feed_T_C=digester_feed_T_C,
    )
    ev = evaluate_plant(plant, solution, params_full, settings)
    eqi = ev.indices["EQI"]
    averages = _benchmark_averages(plant, solution, params_full, effluent_port)
    if _carries(plant, effluent_port, _BYPASS_PORT):  # else no raw sewage in it
        eqi, averages = _bypassed_effluent(
            plant, solution, params_full, effluent_port, eqi, averages
        )
    energy = ev.energy
    return BSM2Evaluation(
        eqi=eqi,
        oci=ev.indices["OCI"],
        aeration_energy=energy["aeration"],
        pumping_energy=energy["pumping"],
        mixing_energy=energy["mixing"],
        sludge_production=ev.sludge["production"],
        carbon_mass=ev.dosing.get("carbon", 0.0),
        methane_production=ev.digester["methane"],
        heating_energy=ev.digester["heating"],
        effluent=averages,
        aerated_tanks=energy["aerated_tanks"],
        air_flow=energy.get("air_flow"),
        sludge_storage_change=ev.sludge["storage_change"],
    )


def _benchmark_averages(plant, solution, params_full, effluent_port):
    """The benchmark effluent averages of the stream ``effluent_port``, with
    the composition of the activated-sludge model (``tank1``'s)."""
    params_asm = plant._params_for_unit("tank1", params_full)
    eff = plant.stream(solution, effluent_port, params_full)
    return effluent_averages(eff, params=params_asm)


def _carries(plant, port: str, source: str) -> bool:
    """Whether the stream ``port`` holds water that left ``source``: it is that
    port, or an outlet of a unit the plant's connections lead to from it."""
    unit = port.partition(".")[0]
    return port == source or any(
        unit in _downstream(plant, conn.to_unit)
        for conn in plant.connections
        if f"{conn.from_unit}.{conn.from_port}" == source
    )


def _bypassed_effluent(plant, solution, params_full, effluent_port, eqi, averages):
    """The EQI and averages of a stream of an influent-bypass plant that carries
    the bypassed flow, its BOD weighted as raw sewage (:func:`_bypass_bod_correction`).

    BSM2 scores the BOD of the bypassed (untreated) flow at the raw-sewage
    BOD5/BODu factor 0.65 rather than the 0.25 of treated effluent, so the
    BOD of the combined effluent is redone over its two component streams:
    the secondary overflow and the diverted influent. A stream the overflow does
    not reach, such as the bypass itself, has the diverted influent only.
    """
    model = plant.units["tank1"].model
    _, _, f_P = _composition(model, plant._params_for_unit("tank1", params_full))
    treated = plant.stream(solution, _EFFLUENT_PORT, params_full)
    bypassed = plant.stream(solution, _BYPASS_PORT, params_full)
    has_treated = _carries(plant, effluent_port, _EFFLUENT_PORT)
    treated_Q = treated.Q if has_treated else jnp.zeros_like(treated.Q)
    eqi, bod_average = _bypass_bod_correction(
        solution.t, eqi, treated_Q, treated.C, bypassed.Q, bypassed.C, model, f_P
    )
    return eqi, {**averages, "BOD": bod_average}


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
        Sludge production (kg TSS/d): the TSS wasted plus the change in the TSS
        the reactors and the settler hold, over the evaluated time.
    mixing_energy : float
        Mixing energy ME (kWh/d): mechanical mixing of the unaerated reactors.
    effluent : dict
        Time/flow-weighted average effluent concentrations (COD, BOD, TSS, TKN,
        SNH, SNO; g/m^3) from :func:`effluent_averages`.
    aerated_tanks : list[str]
        The reactors whose aeration was counted.
    sludge_storage_change : float
        The part of ``sludge_production`` that is the change in the TSS held
        (kg TSS/d), negative when the plant loses solids; the rest was wasted.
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
        "wastage TSS mass flow plus the change in the TSS the plant holds."
    )
    sludge_storage_change: float = 0.0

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
    do_saturation: float = DO_SATURATION,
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
        The plant parameters used for the run (default: the one the solution holds; another raises ``ValueError``).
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
    plant = solved_plant(plant, solution)
    params_full = solution_parameters(plant, solution, params)
    roles = {
        "effluent": effluent_port,
        "internal_recycle": internal_recycle_port,
        "ras": ras_port,
        "wastage": waste_port,
    }
    settings = EvaluationSettings(
        channels=(),
        indices=True,
        roles=roles,
        aeration_system=aeration_system,
        do_saturation=do_saturation,
    )
    ev = evaluate_plant(plant, solution, params_full, settings)
    averages = _benchmark_averages(plant, solution, params_full, effluent_port)
    energy = ev.energy
    return BSM1Evaluation(
        eqi=ev.indices["EQI"],
        oci=ev.indices["OCI"],
        aeration_energy=energy["aeration"],
        pumping_energy=energy["pumping"],
        sludge_production=ev.sludge["production"],
        mixing_energy=energy["mixing"],
        effluent=averages,
        aerated_tanks=energy["aerated_tanks"],
        air_flow=energy.get("air_flow"),
        sludge_storage_change=ev.sludge["storage_change"],
    )
