"""ADM1 anaerobic digester unit for plant-wide (BSM2) simulation.

A continuously-fed, constant-volume mesophilic digester running the ``adm1``
model. It is a CSTR on the *liquid* phase with a gas headspace:

    dC/dt = f_reaction(C) + (Q_in / V_liq) * (C_in - C) * liquid_mask

The reaction term ``model.dCdt`` already contains the ADM1 biochemistry, the
gas–liquid transfer and the overpressure-driven biogas outflow, and the
state-derived charge-balance pH. The dilution term applies only to the liquid
states; the three gas-headspace states (``S_gas_*``) are not diluted by the
feed (``liquid_mask`` is 0 there) — they exchange with the liquid and leave as
biogas purely through the reaction model. The liquid effluent leaves at the
feed flow (constant liquid volume) and carries the liquid states only (the gas
states read 0 in it).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import jax.numpy as jnp

from aquakin.plant._constants import check_positive
from aquakin.plant.coupling import CouplingAware
from aquakin.plant.derived import derived
from aquakin.plant.kinetic import KineticUnit, StaticReactionTemperature, held_temperature_scalars
from aquakin.plant.state_layout import StateLayout, species_block
from aquakin.plant.streams import FEED_T_SCALAR, Stream, mixed_feed, mixed_scalars, total_flow
from aquakin.plant.units import StateOutletsUnit

if TYPE_CHECKING:  # pragma: no cover
    from aquakin.core.model import CompiledModel


# ADM1 gas-headspace states (BSM2 form): not part of the liquid throughput.
ADM1_GAS_SPECIES: tuple[str, ...] = ("S_gas_h2", "S_gas_ch4", "S_gas_co2")


def heated_outlet_scalars(unit: KineticUnit, inputs: dict[str, Stream], params) -> dict:
    """The side-channel scalars a heated digester's outlets carry.

    The flow-weighted inlet scalars (:func:`~aquakin.plant.streams.mixed_scalars`),
    with the temperature replaced by the unit's operating temperature: the
    digester is held at its ``T`` parameter, so what leaves it is at that
    temperature, not at the feed's. The feed temperature rides along as
    :data:`~aquakin.plant.streams.FEED_T_SCALAR`, so an interface back to the
    water line that models a heat exchanger (as BSM2's ``ADM1toASM1`` does)
    restores it. A digester fed only temperature-agnostic streams stays
    agnostic, so it does not set the temperature of a plant that carries none.

    Parameters
    ----------
    unit : KineticUnit
        The heated digester.
    inputs : dict[str, Stream]
        Its inlet streams by port.
    params : jnp.ndarray
        Its parameter vector (its ``T`` parameter is read from it).

    Returns
    -------
    dict[str, jnp.ndarray]
        The outlet scalars.
    """
    scalars = mixed_scalars(inputs, unit.input_ports)
    held = held_temperature_scalars(unit, scalars, params)
    if held is not scalars:
        held[FEED_T_SCALAR] = scalars["T"]
    return held


@dataclass
class ADM1DigesterUnit(StaticReactionTemperature, StateOutletsUnit, KineticUnit, CouplingAware):
    """Continuously-fed ADM1 digester (BSM2 mesophilic, 35 °C).

    Parameters
    ----------
    name : str
    model : CompiledModel
        The ``adm1`` model (26 liquid + 3 gas states).
    volume : float
        Liquid volume ``V_liq`` (m³); the dilution rate is ``Q_in / V_liq``.
    input_port_names : list[str]
        Incoming-stream ports; multiple inflows are Q-weighted-mixed.
    conditions : dict[str, float]
        Spatially-uniform condition values (e.g. ``{"T": 308.15}``). Defaults to
        the model's declared condition defaults. The digester pH is *derived*
        from the state (charge balance) and must not be supplied here.
    output_port : str
        Liquid-effluent output port.

    Other Parameters
    ----------------
    gas_species : tuple[str, ...]
        Headspace states excluded from feed dilution.
    size_parameters : bool
        Make ``volume`` the plant parameter ``"<unit>.volume"``, for a design
        study that sizes the digester (default ``False``: a fixed size). The
        model's ``V_liq`` follows it.
    """

    name: str
    model: CompiledModel
    volume: float
    input_port_names: list[str] = field(default_factory=lambda: ["inlet"])
    conditions: dict[str, float] = field(default_factory=dict)
    gas_species: tuple[str, ...] = ADM1_GAS_SPECIES
    output_port: str = "effluent"
    size_parameters: bool = field(default=False, metadata={"written_when_set": True})

    # The digester is heated and held at a fixed operating temperature, so a
    # HeatBalanceTemperature model does NOT give it a dynamic temperature state
    # (matching the BSM2 protocol: "except the digester, fixed at 35 degC"). A
    # plain class attribute, not a dataclass field, so it never enters the state.
    temperature_fixed = True

    def __post_init__(self) -> None:
        check_positive(self.name, "volume", self.volume)
        # Fill in any unspecified required conditions from the model defaults.
        defaults = {
            name: float(arr[0]) for name, arr in self.model.default_conditions().fields.items()
        }
        conds = {**defaults, **self.conditions}
        self._init_conditions(conds)

    @property
    def _liquid_mask(self) -> jnp.ndarray:
        """1.0 on the liquid states, 0.0 on the gas-headspace states, from the
        live ``model`` and ``gas_species`` (:func:`~aquakin.plant.derived.derived`)."""
        return derived(
            self, "_liquid_mask_memo", (self.model, self.gas_species), self._build_liquid_mask
        )

    def _build_liquid_mask(self) -> jnp.ndarray:
        """Build :attr:`_liquid_mask` from the settings."""
        mask = jnp.ones((self.model.n_species,))
        for sp in self.gas_species:
            if sp in self.model.species_index:
                mask = mask.at[self.model.species_index[sp]].set(0.0)
        return mask

    @property
    def _v_liq_idx(self) -> int | None:
        """The model's ``V_liq`` parameter, which :meth:`_reaction` slaves to
        this unit's liquid volume; ``None`` when the model has none.

        The gas-transfer stoichiometry scales the headspace gain by the liquid
        volume V_liq (a unit of liquid lost to transfer raises the headspace
        concentration by V_liq/V_gas). The model ships V_liq at the BSM2
        default; slaving it makes the transfer correct for any digester size.
        """
        return self.model.param_index.get("V_liq")

    @property
    def state_size(self) -> int:
        return self.model.n_species

    def state_names(self) -> tuple[str, ...]:
        """Names of the state entries, in order: the species concentrations."""
        return tuple(self.model.species)

    def state_layout(self) -> StateLayout:
        """The declared state layout: the species concentrations, held in the
        liquid, except the ``gas_species`` the model carries as headspace
        states, held in ``"gas"``."""
        headspace = {sp: "gas" for sp in self.gas_species if sp in self.model.species_index}
        return StateLayout.of(species_block(self.model, held_in=headspace))

    def compartment_volumes(self, state: jnp.ndarray, params) -> dict:
        """The liquid volume and the headspace volume ``V_gas`` (m³), the
        model parameter when it has one, else the liquid volume. The volumes
        are fixed, so ``state`` is unused."""
        return self._holdup_volumes(params)

    def _holdup_volumes(self, params) -> dict:
        """``{"liquid": V, "gas": V_gas}`` at ``params``: see
        :meth:`compartment_volumes`."""
        V = jnp.asarray(self._size("volume", params), dtype=float)
        idx = self.model.param_index.get("V_gas")
        return {"liquid": V, "gas": params[idx] if idx is not None else V}

    @property
    def input_ports(self) -> list[str]:
        return list(self.input_port_names)

    @property
    def output_ports(self) -> list[str]:
        return [self.output_port]

    def initial_state(self) -> jnp.ndarray:
        return self.model.default_concentrations()

    def coupling_pattern(self):
        """Structural Jacobian sparsity.

        ``self`` is the ADM1 kinetics + gas-transfer + state-derived-pH coupling
        from the rate AST. ``inlet`` is the dilution, which couples each *liquid*
        species' derivative to its own inlet concentration -- the gas-headspace
        states are not fed (``liquid_mask`` is 0 there), so their inlet rows are
        empty.
        """
        import numpy as np

        from aquakin.integrate.colored_jacobian import structural_sparsity_pattern
        from aquakin.plant.coupling import CouplingPattern

        return CouplingPattern(
            self_pattern=structural_sparsity_pattern(self.model),
            inlet_pattern=np.diag(np.asarray(self._liquid_mask) > 0.0),
        )

    def operating_pH(self, state: jnp.ndarray, params: jnp.ndarray) -> jnp.ndarray:
        """The digester's instantaneous, state-derived pH.

        Read from the charge-balance speciation the model already solves each
        step. The ASM<->ADM interfaces use it because BSM2 evaluates
        their inorganic-carbon charge balance at the digester pH. Falls back to
        the static ``pH`` condition if the model declares no speciation.
        """
        fn = self.model.derived_condition_fn
        if fn is None:
            return jnp.reshape(self._condition_arrays["pH"], ())
        return fn(state, params, self._static_conditions(params), 0)["pH"]

    def _state_volume_vector(self, params: jnp.ndarray):
        """Per-species holdup volume (m³): the liquid volume for every state,
        except the three gas-headspace states, which live in the headspace
        volume ``V_gas``.

        The per-species form of :meth:`compartment_volumes`, read by the mass
        balance's inventory and its reaction-production integral, so neither
        has to know the ADM1 gas-headspace layout.

        Parameters
        ----------
        params : jnp.ndarray
            This unit's parameter vector (to read ``V_gas``).

        Returns
        -------
        jnp.ndarray
            Per-species volume vector, shape ``(n_species,)``.
        """
        volumes = self._holdup_volumes(params)
        V, v_gas = volumes["liquid"], volumes["gas"]
        gas = [
            self.model.species_index[sp]
            for sp in self.gas_species
            if sp in self.model.species_index
        ]
        return jnp.full(self.model.n_species, V).at[jnp.asarray(gas, dtype=int)].set(v_gas)

    #: The digester exports COD as biogas (CH₄, H₂) but has no nitrogen gas
    #: phase, so N is left out: if its reactions do not conserve N, the mass
    #: balance shows an imbalance rather than absorbing it as gas.
    reaction_gas_components = frozenset({"COD"})

    def reaction_volumes(self, state: jnp.ndarray, params: jnp.ndarray):
        """The volume each species' reaction term acts in: the liquid volume,
        and ``V_gas`` for the gas-headspace states (:meth:`_state_volume_vector`).

        Parameters
        ----------
        state : jnp.ndarray
            The digester's state (unused: the volumes are fixed).
        params : jnp.ndarray
            This unit's parameter vector (to read ``V_gas``).

        Returns
        -------
        numpy.ndarray
            Shape ``(n_species,)`` (m³).
        """
        return self._state_volume_vector(params)

    def component_inventory(self, state, content, params):
        """Canonical-component inventory held in the digester (``{component:
        grams}``).

        Each liquid state is held at the liquid volume and each gas-headspace
        state at ``V_gas`` (via :meth:`_state_volume_vector`), so the inventory
        is ``Σ_species (C·volume)·content`` per component. Implements the shared
        stateful-unit inventory contract consumed by
        :func:`aquakin.plant.balance.mass_balance`.

        Parameters
        ----------
        state : array
            The digester's flat state vector, shape ``(n_species,)``.
        content : dict of str to ndarray
            ``{component: (n_species,) canonical content}`` for this model.
        params : jnp.ndarray
            This unit's parameter vector (to read ``V_gas``).

        Returns
        -------
        dict of str to float
            ``{component: grams}`` held in the digester.
        """
        import numpy as np

        sv = np.asarray(state)
        vol_vec = np.asarray(self._state_volume_vector(params))
        return {comp: float(np.dot(sv * vol_vec, vec)) for comp, vec in content.items()}

    def compute_outputs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> dict[str, Stream]:
        # Constant liquid volume: effluent flow equals the total inflow, at the
        # digester's operating temperature (heated_outlet_scalars). The liquid
        # leaves; the headspace gas stays (it is vented as biogas), so the
        # effluent carries none of the gas states.
        Q_total = total_flow(inputs[name].Q for name in self.input_port_names)
        scalars_out = heated_outlet_scalars(self, inputs, params)
        C_out = state * self._liquid_mask
        return {self.output_port: Stream(Q=Q_total, C=C_out, model=self.model, scalars=scalars_out)}

    def flow_outputs(self, input_flows: dict, params: jnp.ndarray, ctx=None) -> dict:
        Q_total = total_flow(input_flows[name] for name in self.input_port_names)
        return {self.output_port: Q_total}

    def _reaction(self, C: jnp.ndarray, params: jnp.ndarray, conditions: dict) -> jnp.ndarray:
        """The canonical reaction term with the model's ``V_liq`` parameter slaved
        to this unit's liquid volume, so the gas-transfer headspace gain
        ``V_liq/V_gas`` matches the actual geometry (the model default is BSM2's
        3400 m³)."""
        if self._v_liq_idx is not None:
            params = params.at[self._v_liq_idx].set(self._size("volume", params))
        return super()._reaction(C, params, conditions)

    def _reaction_conditions(
        self, inputs: dict[str, Stream], signals: dict | None, params=None
    ) -> dict:
        """The static conditions: the heated digester runs at its fixed
        temperature (its ``T`` parameter), never a plant temperature."""
        return self._static_conditions(params)

    def rhs(
        self,
        t: jnp.ndarray,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None = None,
    ) -> jnp.ndarray:
        # Mix inflows (Q-weighted) into one feed composition.
        Q_total, C_in = mixed_feed(inputs, self.input_port_names)

        # Reactions, gas transfer and gas outflow, per the plant's time unit.
        reaction = self._reaction(state, params, self._reaction_conditions(inputs, signals, params))
        dilution = (Q_total / self._size("volume", params)) * (C_in - state) * self._liquid_mask
        return reaction + dilution
