"""Hydraulic delay: a first-order lag on a stream's flow and load.

A length of pipe or channel between unit operations delays and smooths the flow
and the pollutant load passing through it. The BSM2 hydraulic-delay element
models this as a first-order lag with a fixed time constant ``tau`` on the
**load** (mass flow ``Q*C``) and the **flow** ``Q`` -- not a fixed-volume tank,
whose residence time would vary with flow::

    d(Q*C_i)/dt = (Q_in*C_in,i - Q*C_i) / tau     # held load relaxes to inlet load
    dQ/dt       = (Q_in - Q) / tau                # held flow relaxes to inlet flow

so the outlet concentration is the lagged load over the lagged flow,
``C_i = (Q*C_i) / Q``. At steady state ``Q -> Q_in`` and ``C -> C_in`` (a pass
through); a flow or load pulse emerges delayed and rounded with time constant
``tau``.

The state is ``[load_0..load_{n-1}, Q]`` (the per-species loads plus the flow).
Because the *outlet flow* is the held-flow state, :meth:`flow_outputs` reads it
from the :class:`~aquakin.plant.units.FlowContext` the plant passes when
resolving the flow network.

The lag holds material in transit: the outflow is the held load ``L_i``, so
``d(held mass)/dt = Q_in*C_in,i - L_i`` is satisfied by a held mass of
``tau*L_i``. :meth:`component_inventory` reports that mass to the plant mass
balance.

The BSM2 reference uses ``tau`` ~ 1e-4 d -- a near-instantaneous lag whose role
is to break algebraic loops in a sequential-modular solver. ``aquakin`` resolves
recycles directly in one monolithic solve, so it does not need the delay for
that; the unit is here to model a *physical* transport delay (set ``tau`` to the
real hydraulic residence time) and to complete the BSM2 element set.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.plant._constants import EPS_Q
from aquakin.plant.flow_setpoint import FlowParameterized
from aquakin.plant.state_layout import CLOCK, StateEntry, StateLayout, scalar
from aquakin.plant.streams import Stream
from aquakin.plant.units import DeclaredStateUnit, StateOutletsUnit, context_state

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


@dataclass
class HydraulicDelayUnit(DeclaredStateUnit, StateOutletsUnit, FlowParameterized):
    """A first-order hydraulic lag on a stream's flow and load.

    Parameters
    ----------
    name : str
        Unit identifier.
    model : CompiledModel
        Model of the passed stream.
    tau : float
        Lag time constant (d). Smaller is faster (less delay). The plant
        parameter ``"<unit>.tau"``.
    input_port, output_port : str, optional
        Port names (default ``"in"`` / ``"out"``).

    Other Parameters
    ----------------
    initial_flow : float, optional
        Initial held flow ``Q`` (m³/d) seeding the state. Default 0. **Set this
        to the expected influent flow** for a steady start: the outlet flow IS
        the held-flow state, so a default of 0 makes the unit emit no flow until
        ~``tau`` has elapsed -- a non-physical no-flow transient that starves the
        whole downstream plant on a cold start. ``build_bsm2(hydraulic_delay=...)``
        seeds it with the reference flow for exactly this reason.
    initial_concentrations : jnp.ndarray, optional
        Initial held concentrations, shape ``(n_species,)``. Defaults to the
        model's default concentrations.
    """

    name: str
    model: CompiledModel
    tau: float
    initial_flow: float = 0.0
    initial_concentrations: jnp.ndarray | None = None
    input_port: str = "in"
    output_port: str = "out"

    parameter_settings = ("tau",)

    def __post_init__(self) -> None:
        if self.tau <= 0:
            raise ValueError(f"HydraulicDelayUnit '{self.name}': tau must be > 0; got {self.tau}")

    def state_layout(self) -> StateLayout:
        """The declared state layout: each species' held load (its
        concentration unit times m³ per plant time unit), in transit, then the
        held flow ``Q``. A load held for ``tau`` is ``tau`` times the load of
        material in transit, so the transit compartment's measure is ``tau``."""
        loads = tuple(
            StateEntry(
                name=sp,
                phase=self.model.species_phases[sp],
                unit=f"{self.model.units_of(sp)}·m3/{CLOCK}",
                compartment="transit",
                carries=((sp, 1.0),),
            )
            for sp in self.model.species
        )
        return StateLayout.of(loads, (scalar("Q", f"m3/{CLOCK}"),))

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """The lag ``tau`` (plant time units), which turns a held load into
        the amount in transit."""
        return {"transit": self._setting("tau", params)}

    @property
    def input_ports(self) -> list[str]:
        return [self.input_port]

    @property
    def output_ports(self) -> list[str]:
        return [self.output_port]

    def initial_state(self) -> jnp.ndarray:
        C0 = (
            self.model.default_concentrations()
            if self.initial_concentrations is None
            else jnp.asarray(self.initial_concentrations)
        )
        Q0 = jnp.asarray(float(self.initial_flow))
        return jnp.concatenate([Q0 * C0, jnp.reshape(Q0, (1,))])

    def _flow_and_conc(self, state: jnp.ndarray):
        """Return ``(Q, C)`` from the held loads and flow."""
        Q = state[-1]
        loads = state[: self.model.n_species]
        C = loads / (Q + EPS_Q)
        return Q, C

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        Q, C = self._flow_and_conc(state)
        # Side-channel scalars pass straight through (T(out)=T(in), etc.).
        return {
            self.output_port: Stream(
                Q=Q, C=C, model=self.model, scalars=inputs[self.input_port].scalars
            )
        }

    def component_inventory(self, state, content, params) -> dict[str, float]:
        """Component inventory in transit (``{component: grams}``).

        The held load ``L`` (g per plant time unit) leaves at rate ``L`` and is
        refilled at the inlet load, so the material in transit is ``tau*L``:
        the inventory is ``tau * sum(L * content)``.

        Parameters
        ----------
        state : jnp.ndarray
            The unit's state ``[load_0..load_{n-1}, Q]``, shape ``(n_species + 1,)``.
        content : dict[str, jnp.ndarray]
            Per-component content of each species, each shape ``(n_species,)``.
        params : jnp.ndarray
            The unit's parameter vector (``tau`` is the plant parameter
            ``"<unit>.tau"``).

        Returns
        -------
        dict[str, float]
            Grams of each component held in the lag.
        """
        held = float(self._setting("tau", params)) * np.asarray(state)[: self.model.n_species]
        return {comp: float(np.dot(held, vec)) for comp, vec in content.items()}

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        """The outlet flow is the held-flow state (the delayed flow), read from
        the unit's own state in ``ctx``."""
        return {self.output_port: context_state(ctx, self.name)[-1]}

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        s_in = inputs[self.input_port]
        loads = state[: self.model.n_species]
        Q = state[-1]
        inv_tau = 1.0 / self._setting("tau", params)
        dloads = (s_in.Q * s_in.C - loads) * inv_tau
        dQ = jnp.reshape((s_in.Q - Q) * inv_tau, (1,))
        return jnp.concatenate([dloads, dQ])
