"""Disinfection unit operations: UV dose-response and chlorine CT / log-removal.

Effluent-permit work needs disinfection sizing and a pathogen log-removal credit.
The reaction *models* ``uv_h2o2`` / ``ozone_bromate`` model the oxidation
chemistry, but neither is a disinfection *unit op* that reduces a pathogen
indicator in the flowsheet. This module adds two, plus the credit physics behind
them:

* :class:`UVUnit` -- a UV reactor. The **dose** is the average fluence rate times
  the exposure time (``V/Q``), corrected for the water's UV transmittance (UVT);
  a log-linear **dose-response** (with optional tailing) gives the
  log-inactivation.
* :class:`ChlorineContactUnit` -- a chlorine contact tank. The applied chlorine
  **residual** is a dynamic state that decays first-order; the **CT** (residual ×
  the T10 contact time) drives a CT-based log-removal credit. T10 comes from a
  baffling factor (``T10 = baffling·V/Q``) or, for a non-ideal contactor, from a
  measured/simulated residence-time distribution (:func:`t10_from_rtd`, reusing
  :mod:`aquakin.utils.rtd`).

Both **pass the process (ASM) stream through unchanged** -- disinfection does not
materially change COD/N/P at this fidelity -- and reduce the **indicator-organism
density carried on the stream** (``Stream.org``, the disinfection analogue of the
temperature scalar), falling back to the unit's design ``inlet_density`` when the
inlet carries none. So the indicator is tracked through the flowsheet (mixers
flow-weight it over the inlets that carry one: water that bypasses the unit
carries none and is left out, unless a ``UVUnit`` of ``intensity=0`` puts the
untreated density on it) and the disinfection unit applies the log-inactivation,
matching the behaviour of the commercial process simulators.

The credit physics is exposed as pure, AD-clean functions (``uv_dose`` /
``uv_log_inactivation`` / ``ct_value`` / ``ct_log_removal`` / ``t10_from_baffling``
/ ``t10_from_rtd``) so a contactor can be sized or a credit computed standalone.

Units: the standalone functions are unit-agnostic (the caller keeps them
consistent). The units convert the plant residence time ``V/Q`` (in the plant's
time unit -- days for the BSM family) to seconds for the UV dose (fluence rate in
mW/cm², dose in mJ/cm²); the chlorine T10/CT stay in the plant time unit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax.numpy as jnp
from jax.typing import ArrayLike

from aquakin.integrate._common import native_time_factor
from aquakin.plant._constants import (
    EPS_Q,
    SECONDS_PER_DAY,
    check_fraction,
    check_not_negative,
    check_positive,
)
from aquakin.plant.sized import SizedUnit
from aquakin.plant.state_layout import StateLayout, scalar
from aquakin.plant.streams import Stream
from aquakin.plant.units import DeclaredStateUnit, StatelessUnit
from aquakin.utils.units import conversion_factor

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


# --- UV credit physics ------------------------------------------------------


def _seconds_per(time_unit: str | None) -> float:
    """Seconds in one ``time_unit``; one day when it is ``None`` or unreadable."""
    factor = None if time_unit is None else conversion_factor(time_unit, "s")
    return SECONDS_PER_DAY if factor is None else float(factor)


def uvt_intensity_factor(uvt: ArrayLike | None, uvt_ref: ArrayLike | None) -> jnp.ndarray | float:
    """First-order UV-transmittance correction on the average fluence rate.

    The average intensity in a UV reactor falls as the water absorbs more UV. With
    ``uvt`` / ``uvt_ref`` the % transmittance (per cm) at operating / reference
    conditions, this returns the linear ratio ``uvt / uvt_ref`` -- a first-order
    correction; an exact treatment needs the reactor geometry and a
    dose-distribution (UVDGM) model. ``uvt is None`` returns 1 (no correction)."""
    if uvt is None or uvt_ref is None:
        return 1.0
    return jnp.asarray(uvt) / jnp.asarray(uvt_ref)


def uv_dose(
    intensity: ArrayLike,
    exposure_time: ArrayLike,
    *,
    uvt: ArrayLike | None = None,
    uvt_ref: ArrayLike | None = None,
) -> jnp.ndarray:
    """UV dose (fluence) = average fluence rate × exposure time.

    ``intensity`` is the average fluence rate (e.g. mW/cm²) and ``exposure_time``
    the contact time in the matching time unit (seconds → dose in mJ/cm²),
    optionally scaled by the UVT correction :func:`uvt_intensity_factor`."""
    return jnp.asarray(intensity) * uvt_intensity_factor(uvt, uvt_ref) * jnp.asarray(exposure_time)


def uv_log_inactivation(
    dose: ArrayLike, d10: ArrayLike, *, max_log: ArrayLike | None = None
) -> jnp.ndarray:
    """Log-inactivation from a UV dose by a log-linear dose-response.

    ``log10(N/N0) = dose / d10`` where ``d10`` is the dose for one log of
    inactivation (mJ/cm²/log). Optionally capped at ``max_log`` to represent
    tailing (a resistant subpopulation)."""
    log = jnp.asarray(dose) / d10
    if max_log is not None:
        log = jnp.minimum(log, max_log)
    return log


# --- chlorine credit physics ------------------------------------------------


def t10_from_baffling(
    volume: ArrayLike, flow: ArrayLike, baffling_factor: ArrayLike
) -> jnp.ndarray:
    """T10 contact time from the baffling factor: ``T10 = baffling·V/Q``.

    The baffling factor is the ratio of the T10 (the time below which 10 % of the
    flow exits) to the mean hydraulic residence time ``V/Q`` -- ~0.1 for an
    unbaffled tank, ~0.7 for a well-baffled one, 1.0 for ideal plug flow."""
    return jnp.asarray(baffling_factor) * jnp.asarray(volume) / (jnp.asarray(flow) + EPS_Q)


def t10_from_rtd(t: jnp.ndarray, C: jnp.ndarray) -> jnp.ndarray:
    """T10 contact time from a measured/simulated residence-time distribution.

    Reuses :func:`aquakin.utils.rtd.percentile_time` (the 10th percentile -- the
    ``q=0.10`` quantile -- of the cumulative residence-time distribution) -- the
    non-ideal-contactor alternative to a baffling-factor estimate."""
    from aquakin.utils.rtd import percentile_time

    return percentile_time(t, C, 0.10)


def ct_value(residual: ArrayLike, t10: ArrayLike) -> jnp.ndarray:
    """CT = disinfectant residual × T10 contact time (e.g. mg·min/L)."""
    return jnp.asarray(residual) * jnp.asarray(t10)


def ct_log_removal(
    ct: ArrayLike, ct_per_log: ArrayLike, *, max_log: ArrayLike | None = None
) -> jnp.ndarray:
    """Log-removal from a CT value by a CT-based credit (Chick–Watson form).

    ``log = CT / ct_per_log`` where ``ct_per_log`` is the CT that earns one log of
    inactivation (from the regulatory CT tables for the target organism, pH and
    temperature). Optionally capped at ``max_log``."""
    log = jnp.asarray(ct) / ct_per_log
    if max_log is not None:
        log = jnp.minimum(log, max_log)
    return log


def _apply_log_removal(org_in, log_inactivation):
    """Reduce an indicator density by a log-inactivation: ``N = N0·10^(-log)``."""
    return org_in * 10.0 ** (-log_inactivation)


# --- UV reactor unit --------------------------------------------------------


@dataclass
class UVUnit(StatelessUnit, SizedUnit):
    """A UV disinfection reactor (stateless): dose-driven log-inactivation.

    Passes the process stream through unchanged and reduces the indicator-organism
    density (``Stream.org``, else ``inlet_density``) by the dose-response
    log-inactivation. The dose is ``intensity · exposure · UVT-factor`` with the
    exposure time the (baffling-scaled) residence time ``V/Q`` converted to
    seconds.

    Parameters
    ----------
    name : str
    model : CompiledModel
    volume : float
        Reactor volume (m³); the exposure time is ``baffling_factor·V/Q``.
    intensity : float
        Average UV fluence rate (mW/cm²) at the reference UVT. The plant
        parameter ``"<unit>.intensity"``.
    d10 : float
        Dose for one log of inactivation (mJ/cm²/log).
    uvt, uvt_ref : float, optional
        Operating / reference UV transmittance (% per cm) for the first-order
        intensity correction (:func:`uvt_intensity_factor`). Both ``None`` = no
        correction.
    input_port, output_port : str

    Other Parameters
    ----------------
    max_log : float, optional
        Cap on the log-inactivation (tailing). ``None`` = uncapped.
    baffling_factor : float
        T10/HRT short-circuiting factor on the exposure time. Default 1.0.
    inlet_density : float
        Indicator density used when the inlet stream carries none (``org`` is
        ``None``). Default 0. Untreated water mixed back downstream needs one
        too: pass the bypass through a unit of ``intensity=0`` with the same
        density, or a mixer leaves it out of the count.
    size_parameters : bool
        Make ``volume`` the plant parameter ``"<unit>.volume"``, for a design
        study that sizes the reactor (default ``False``: a fixed size).
    """

    name: str
    model: CompiledModel
    volume: float
    intensity: float
    d10: float
    uvt: float | None = None
    uvt_ref: float | None = None
    max_log: float | None = None
    baffling_factor: float = 1.0
    inlet_density: float = 0.0
    input_port: str = "in"
    output_port: str = "out"
    size_parameters: bool = field(default=False, metadata={"written_when_set": True})

    parameter_settings = ("intensity",)

    # ----- stateless ------------------------------------------------------
    def __post_init__(self) -> None:
        check_positive(self.name, "volume", self.volume)
        check_positive(self.name, "d10", self.d10)
        if (self.uvt is None) != (self.uvt_ref is None):
            given, missing = ("uvt", "uvt_ref") if self.uvt_ref is None else ("uvt_ref", "uvt")
            raise ValueError(
                f"UVUnit '{self.name}': {given} without {missing} corrects nothing. The "
                "intensity is scaled by uvt / uvt_ref, the transmittance now over the one it "
                "was measured at: give both, or neither."
            )
        check_positive(self.name, "baffling_factor", self.baffling_factor)
        check_fraction(self.name, baffling_factor=self.baffling_factor)
        check_not_negative(
            self.name,
            intensity=self.intensity,
            inlet_density=self.inlet_density,
            max_log=self.max_log,
            uvt=self.uvt,
            uvt_ref=self.uvt_ref,
        )

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return [self.output_port]

    def set_time_unit(self, time_unit: str | None) -> None:
        """Convert the residence time ``V/Q`` (in the plant's time unit) to
        seconds from ``time_unit``; days when the plant has none (see
        :class:`~aquakin.plant.units.PlantTimeUnitAware`)."""
        self._seconds_per_time = _seconds_per(time_unit)

    # ----- behaviour ------------------------------------------------------
    def exposure_seconds(self, flow, params=None) -> jnp.ndarray:
        """Exposure time (s): the baffling-scaled residence ``V/Q`` (in the
        plant's time unit) converted to seconds, at the ``volume`` of the unit's
        parameter vector ``params`` (its own when ``None``)."""
        hrt = self.baffling_factor * self._size("volume", params) / (jnp.asarray(flow) + EPS_Q)
        return hrt * getattr(self, "_seconds_per_time", SECONDS_PER_DAY)

    def log_inactivation(self, flow, params=None) -> jnp.ndarray:
        """The UV log-inactivation at the given throughflow, at the ``intensity``
        of the unit's parameter vector ``params`` (its own when ``None``)."""
        dose = uv_dose(
            self._setting("intensity", params),
            self.exposure_seconds(flow, params),
            uvt=self.uvt,
            uvt_ref=self.uvt_ref,
        )
        return uv_log_inactivation(dose, self.d10, max_log=self.max_log)

    def compute_outputs(self, t, state, inputs, params, signals=None) -> dict:
        s_in = inputs[self.input_port]
        org_carried = s_in.scalars.get("org")
        org_in = org_carried if org_carried is not None else self.inlet_density
        org_out = _apply_log_removal(org_in, self.log_inactivation(s_in.Q, params))
        return {
            self.output_port: Stream(
                Q=s_in.Q, C=s_in.C, model=self.model, scalars={**s_in.scalars, "org": org_out}
            )
        }

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params, ctx=None) -> dict:
        return {self.output_port: input_flows[self.input_port]}


# --- chlorine contact unit --------------------------------------------------


@dataclass
class ChlorineContactUnit(DeclaredStateUnit, SizedUnit):
    """A chlorine contact tank: CT-driven log-removal with residual decay.

    The applied chlorine **residual** is a dynamic state (a completely-mixed tank
    with first-order decay, ``dCl/dt = (Q/V)(dose − Cl) − k_decay·Cl``); the CT
    credit ``residual × T10`` drives the log-removal. Passes the process stream
    through and reduces the indicator-organism density (``Stream.org``, else
    ``inlet_density``). ``dechlorinate`` reports the discharged residual as zero
    (the credit is already earned in the tank) -- e.g. a downstream bisulfite dose.

    Parameters
    ----------
    name : str
    model : CompiledModel
    volume : float
        Contact-tank volume (m³).
    dose : float
        Applied chlorine dose at the inlet (g/m³, i.e. mg/L of chlorine). The
        plant parameter ``"<unit>.dose"``.
    ct_per_log : float
        CT (residual × T10) that earns one log of inactivation, in the same units
        as ``residual × time`` (from the regulatory CT tables for the organism /
        pH / temperature). **Time-unit trap:** ``T10 = baffling·V/Q`` is in the
        plant's time unit (days for the BSM models, whose rate constants are
        ``1/d``), while the regulatory CT tables are in **mg·min/L**. Supply
        ``ct_per_log`` in the *plant* time unit -- e.g. for a days-based plant
        multiply a mg·min/L table value by ``1/1440`` (min→day) -- or both the CT
        and the credit are off by ``1440×``. ``V``/``Q`` and ``decay_rate`` are in
        that same plant time unit. :meth:`Plant.check_units` reports the value
        in mg·min/L on a plant whose clock is not minutes.
    decay_rate : float
        First-order chlorine-decay rate, per the plant's time unit. Default 0.
    dechlorinate : bool
        If true, the reported discharged residual is 0. Default False.
    input_port, output_port : str

    Other Parameters
    ----------------
    baffling_factor : float
        T10/HRT factor for the contact time (``T10 = baffling·V/Q``). Default 0.5.
    max_log : float, optional
        Cap on the log-removal. ``None`` = uncapped.
    inlet_density : float
        Indicator density used when the inlet carries none. Default 0.
    initial_residual : float
        Initial chlorine residual state (g/m³). Default 0.
    size_parameters : bool
        Make ``volume`` the plant parameter ``"<unit>.volume"``, for a design
        study that sizes the contact tank (default ``False``: a fixed size).
    """

    name: str
    model: CompiledModel
    volume: float
    dose: float
    ct_per_log: float
    decay_rate: float = 0.0
    baffling_factor: float = 0.5
    max_log: float | None = None
    inlet_density: float = 0.0
    initial_residual: float = 0.0
    dechlorinate: bool = False
    input_port: str = "in"
    output_port: str = "out"
    size_parameters: bool = field(default=False, metadata={"written_when_set": True})

    parameter_settings = ("dose",)

    def __post_init__(self) -> None:
        check_positive(self.name, "volume", self.volume)
        check_positive(self.name, "baffling_factor", self.baffling_factor)
        check_fraction(self.name, baffling_factor=self.baffling_factor)
        check_not_negative(
            self.name,
            dose=self.dose,
            decay_rate=self.decay_rate,
            inlet_density=self.inlet_density,
            initial_residual=self.initial_residual,
            max_log=self.max_log,
        )
        if self.ct_per_log <= 0.0:
            raise ValueError(f"ChlorineContactUnit '{self.name}': ct_per_log must be > 0.")

    def units_advisories(self, time_unit: str | None) -> list[str]:
        """Report ``ct_per_log`` in the CT tables' mg·min/L when the plant's
        clock is not minutes (:class:`~aquakin.plant.units.UnitsAdvisoryUnit`).

        ``ct_per_log`` is read in g/m³ times the plant's time unit, unconverted,
        while the regulatory CT tables are in mg·min/L, so on a plant in days a
        table value taken as given is 1440 times too large a credit threshold.
        The message gives the value in mg·min/L, so a reader can compare it with
        the table.

        Parameters
        ----------
        time_unit : str or None
            The plant's time unit; ``None`` (no clock) reports nothing.

        Returns
        -------
        list of str
            One message, or none on a plant in minutes or without a clock.
        """
        if time_unit is None:
            return []
        minutes = native_time_factor("min", time_unit)
        if minutes == 1.0:
            return []
        return [
            f"ct_per_log = {self.ct_per_log:g} is read in mg/L x {time_unit} (the plant's "
            f"clock), which is {self.ct_per_log * minutes:g} mg·min/L; CT tables are in "
            f"mg·min/L, so divide a table value by {minutes:g}."
        ]

    # ----- one-state: chlorine residual -----------------------------------
    def state_layout(self) -> StateLayout:
        """The declared state layout: the chlorine ``residual`` (g/m³), a
        dissolved material the model does not track, so it carries no model
        content."""
        return StateLayout.of((scalar("residual", "g/m3", phase="soluble"),))

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """None: the residual carries no model content."""
        return {}

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return [self.output_port]

    def initial_state(self) -> jnp.ndarray:
        return jnp.asarray([float(self.initial_residual)])

    # ----- behaviour ------------------------------------------------------
    def ct(self, residual, flow, params=None) -> jnp.ndarray:
        """CT = residual × T10, with ``T10 = baffling·V/Q`` (plant time unit), at
        the ``volume`` of the unit's parameter vector ``params`` (its own when
        ``None``)."""
        t10 = t10_from_baffling(self._size("volume", params), flow, self.baffling_factor)
        return ct_value(residual, t10)

    def log_removal(self, residual, flow, params=None) -> jnp.ndarray:
        """The chlorine CT log-removal at the given residual and throughflow, at
        the unit's parameter vector ``params`` (its own when ``None``)."""
        return ct_log_removal(
            self.ct(residual, flow, params), self.ct_per_log, max_log=self.max_log
        )

    def compute_outputs(self, t, state, inputs, params, signals=None) -> dict:
        s_in = inputs[self.input_port]
        residual = state[0]
        org_carried = s_in.scalars.get("org")
        org_in = org_carried if org_carried is not None else self.inlet_density
        org_out = _apply_log_removal(org_in, self.log_removal(residual, s_in.Q, params))
        return {
            self.output_port: Stream(
                Q=s_in.Q, C=s_in.C, model=self.model, scalars={**s_in.scalars, "org": org_out}
            )
        }

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params, ctx=None) -> dict:
        return {self.output_port: input_flows[self.input_port]}

    def rhs(self, t, state, inputs, params, signals=None) -> jnp.ndarray:
        # Completely-mixed contact tank: the inlet chlorine is the applied dose;
        # the residual fills toward it and decays first-order.
        s_in = inputs[self.input_port]
        residual = state[0]
        volume = self._size("volume", params)
        loading = s_in.Q / volume * (self._setting("dose", params) - residual)
        d_res = loading - self.decay_rate * residual
        return jnp.reshape(d_res, (1,))

    def discharged_residual(self, state) -> float:
        """The chlorine residual leaving the tank (0 if dechlorinated)."""
        return 0.0 if self.dechlorinate else float(jnp.asarray(state)[0])
