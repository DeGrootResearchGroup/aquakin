"""Ideal point separator — a simpler alternative to the full Takács model.

The :class:`IdealClarifier` assumes instantaneous, perfect separation:
particulates split between overflow and underflow such that the underflow
is concentrated by a fixed *thickening ratio* relative to the inlet (or,
equivalently, the overflow has a fixed *capture efficiency* of particulates).
Solubles pass through unchanged.

This is appropriate for BSM1-style demos where the focus is the upstream
biology and the clarifier serves mainly to recycle biomass via the RAS.
It produces deterministic, stable behaviour without the per-layer
mass-balance dynamics. For literature-comparable BSM1 effluent metrics,
use the layered :class:`aquakin.plant.takacs.TakacsClarifier` instead
(the default of ``build_bsm1`` and ``build_a2o``; ``use_takacs=False`` selects this one);
both expose the same ports, so they are drop-in interchangeable in a flowsheet.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.plant._constants import ASM1_SETTLING_SPECIES, species_mask
from aquakin.plant._flow_split import (
    split_controlled_flows,
    validate_controlled_split,
)
from aquakin.plant.derived import derived
from aquakin.plant.flow_setpoint import NamedConstantsUnit
from aquakin.plant.species_hints import settling_hint
from aquakin.plant.streams import Stream, split_by_capture
from aquakin.plant.units import StatelessUnit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


@dataclass
class IdealClarifier(StatelessUnit, NamedConstantsUnit):
    """Stateless ideal solid/liquid separator.

    Soluble species pass through to both outflow streams at the inlet
    concentration. Particulate species are split:

    - ``capture_efficiency`` (default 0.998): fraction of inflowing
      particulate mass that goes to the underflow.
    - The overflow gets the remainder.

    The underflow's particulate concentrations are determined by mass
    balance: ``C_under = capture * Q_in * C_in / Q_under`` per species.
    The overflow concentrations follow similarly with ``(1 - capture)``.

    Parameters
    ----------
    name : str
    model : CompiledModel
    overflow_Q : float or str, optional
        Fixed overflow (effluent) flow rate (m³/d); underflow takes the remainder.
        Supply exactly one of ``overflow_Q`` or ``underflow_Q``. Either may be
        an expression of time (``"385 + 75*sin(2*pi*t)"``), clipped to ``>= 0``.
    underflow_Q : float or str, optional
        Fixed underflow flow rate (m³/d): the controlled RAS+wastage pump flow,
        ``Q_r + Q_w``; the overflow (effluent) is then the remainder and
        tracks the feed (``Q_e = Q_f - Q_u``, the BSM convention). Preferred
        for plants with dynamic influent -- a fixed overflow forces a
        near-singular recycle-flow gain. Supply exactly one of ``overflow_Q``
        or ``underflow_Q``.
    capture_efficiency : float
        Fraction of inflowing particulate mass directed to the underflow.
        Default 0.998 (typical BSM1 clarifier; corresponds to ~99.8% of
        biomass returned via RAS). The plant parameter
        ``"<unit>.capture_efficiency"``, as is the controlled flow.
    input_port : str
    overflow_port : str
    underflow_port : str
    constants : dict[str, float]
        Named numbers the settings written as expressions read (``"Q0 + A*sin(2*pi*t)"`` with ``{"Q0": 385.0, "A": 75.0}``).
        Each is the plant parameter ``"<unit>.<name>"`` (default: none).

    Other Parameters
    ----------------
    particulate_species : list[str]
        Species names treated as particulates. Default is the ASM1 set.
    """

    name: str
    model: CompiledModel
    overflow_Q: float | str | None = None
    underflow_Q: float | str | None = None
    capture_efficiency: float = 0.998
    particulate_species: list[str] = field(default_factory=lambda: list(ASM1_SETTLING_SPECIES))
    input_port: str = "inlet"
    overflow_port: str = "overflow"
    underflow_port: str = "underflow"
    constants: dict[str, float] = field(default_factory=dict, metadata={"written_when_set": True})

    parameter_settings = ("overflow_Q", "underflow_Q", "capture_efficiency")

    # state_size / initial_state / rhs come from StatelessUnit.

    def __post_init__(self) -> None:
        if not (0.0 <= self.capture_efficiency <= 1.0):
            raise ValueError(f"capture_efficiency must be in [0, 1]; got {self.capture_efficiency}")
        validate_controlled_split(
            f"IdealClarifier '{self.name}'", self.overflow_Q, self.underflow_Q
        )
        # The controlled outflow (underflow or overflow) is a flow setpoint (a
        # differentiable parameter, or an expression of time); the other
        # outflow is the remainder. Both the flow rule and the material split
        # read it through ``_setting``.
        self._flow_setpoints()  # read any expression now: a bad one fails here
        _ = self._particulate_mask  # built now, so an unknown species is refused here

    @property
    def _ctrl(self) -> str:
        """The controlled outflow: ``"underflow"`` when ``underflow_Q`` is set,
        else ``"overflow"``."""
        return "underflow" if self.underflow_Q is not None else "overflow"

    @property
    def _particulate_mask(self) -> jnp.ndarray:
        """A ``(n_species,)`` mask, 1.0 on the particulates and 0.0 on the
        solubles, of the live settings (:func:`~aquakin.plant.derived.derived`)."""
        return derived(
            self,
            "_mask_memo",
            (self.model, self.particulate_species),
            lambda: species_mask(
                self.model,
                self.particulate_species,
                what="particulate species",
                advice=lambda: settling_hint(self.model, "particulate_species"),
            ),
        )

    def separated_solids(self) -> tuple[str, Sequence[str]]:
        """The particulates that settle (:class:`~aquakin.plant.units.SolidsSeparatingUnit`)."""
        return "particulate_species", self.particulate_species

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return [self.overflow_port, self.underflow_port]

    def _split_flows(self, Q_in: jnp.ndarray, params: jnp.ndarray, clamp: bool, t):
        val = self._setting(f"{self._ctrl}_Q", params, t)
        if self._ctrl == "underflow":
            return split_controlled_flows(None, val, Q_in, clamp)
        return split_controlled_flows(val, None, Q_in, clamp)

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        s_in = inputs[self.input_port]
        Q_in = s_in.Q
        # The non-controlled outflow is the remainder, clamped into [0, Q_in]:
        # neither overflow nor underflow can go negative (the mass/Q blow-up
        # hazard during the recycle-flow startup transient; closes issue #17).
        # Mass-conserving (the two outflows sum to Q_in) and inactive at steady
        # state.
        Q_over, Q_under = self._split_flows(Q_in, params, clamp=True, t=t)

        # Particulate mass partitioned by capture: ``capture_efficiency`` of each
        # particulate's inflowing mass goes to the underflow, the rest to the
        # overflow; solubles pass through by flow.
        C_under, C_over = split_by_capture(
            s_in.C,
            self._particulate_mask,
            self._setting("capture_efficiency", params),
            Q_in,
            Q_under,
            Q_over,
        )

        return {
            self.overflow_port: Stream(Q=Q_over, C=C_over, model=self.model, scalars=s_in.scalars),
            self.underflow_port: Stream(
                Q=Q_under, C=C_under, model=self.model, scalars=s_in.scalars
            ),
        }

    constant_flow_gain = True

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """Linear flow rule for the recycle-flow solve: the controlled flow
        (``underflow_Q`` or ``overflow_Q``) is the setpoint at the context's
        time and the other outflow is the remainder, so the map stays affine and
        ``Plant._resolve_flows`` is exact. The clamp in ``compute_outputs`` is the concentration-stage
        safeguard, inactive at steady state."""
        Q_in = input_flows[self.input_port]
        t = None if ctx is None else ctx.t
        Q_over, Q_under = self._split_flows(Q_in, params, clamp=False, t=t)
        return {self.overflow_port: Q_over, self.underflow_port: Q_under}
