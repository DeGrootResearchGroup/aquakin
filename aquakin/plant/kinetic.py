"""Shared reaction and operating-temperature pieces of the kinetic plant units.

Every unit that evaluates a kinetic model in its ``rhs`` (the CSTR, MBR, SBR,
IFAS/MBBR tank and ADM1 digester) needs the same four things: the model's
conditions checked and broadcast to the length-1 arrays the rate functions
index, the temperature its kinetics run at, the reaction term itself, and (for
the units whose temperature an operator sets) a way to change that temperature.
:class:`KineticUnit` and :class:`AdjustableTemperatureUnit` hold the one
implementation of each, so the units cannot drift apart.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, cast

import jax.numpy as jnp
import numpy as np

from aquakin.core.conditions import refuse_conditions_on_other_scale, refuse_undeclared_conditions
from aquakin.core.temperature import from_kelvin, refuse_temperature_on_other_scale, to_kelvin
from aquakin.plant.derived import derived
from aquakin.plant.sized import SizedUnit
from aquakin.plant.streams import mixed_scalars
from aquakin.plant.temperature import OPERATING_T_SIGNAL
from aquakin.plant.units import ModelTimeScaling
from aquakin.utils.unit_convert import temperature_scale

if TYPE_CHECKING:
    from aquakin.core.model import CompiledModel
    from aquakin.plant.streams import Stream


class StaticReactionTemperature:
    """Mixin of a kinetic unit whose kinetics always run at its static
    temperature, whatever its inlets (the heated digesters, the SBR): it is a
    :class:`~aquakin.plant.units.StaticReactionTemperatureUnit`, so a report
    reads that temperature without rebuilding the unit's inlet streams."""

    def static_reaction_temperature_K(self, params):
        """The temperature (K) the unit's kinetics run at: its static ``T`` at
        ``params`` (:meth:`KineticUnit.static_temperature_K`), ``None`` when
        the model has no ``T`` condition."""
        return cast("KineticUnit", self).static_temperature_K(params)


def held_temperature_scalars(unit, scalars: dict, params) -> dict:
    """Outlet scalars of a unit held at its static temperature.

    ``scalars`` (the unit's flow-weighted inlet scalars) with ``T`` replaced by
    the unit's static temperature at ``params``: a unit whose kinetics run at
    its ``T`` parameter (the heated digester, the SBR) sends out what it holds
    at that temperature, not at the feed's. A unit fed only
    temperature-agnostic streams stays agnostic, so it does not set the
    temperature of a plant that carries none.

    Parameters
    ----------
    unit : KineticUnit
        The unit.
    scalars : dict[str, jnp.ndarray]
        Its mixed inlet scalars (:func:`~aquakin.plant.streams.mixed_scalars`).
    params : jnp.ndarray
        Its parameter vector (its ``T`` parameter is read from it).

    Returns
    -------
    dict[str, jnp.ndarray]
        The outlet scalars; ``scalars`` itself when there is no ``T`` to hold.
    """
    T = unit.static_temperature_K(params)
    if "T" not in scalars or T is None:
        return scalars
    mixed = jnp.asarray(scalars["T"])
    return {**scalars, "T": jnp.broadcast_to(jnp.asarray(T, dtype=mixed.dtype), mixed.shape)}


def model_temperature_scale(model: CompiledModel) -> str:
    """The scale of ``model``'s ``T`` condition: ``"kelvin"`` or ``"celsius"``.

    Read from the condition's declared ``units:``; a model that declares none
    (or a unit that is not a temperature) is taken to be in kelvin, the scale
    every plant temperature is in, and :func:`~aquakin.plant.units_check`
    reports it.

    Parameters
    ----------
    model : CompiledModel
        The model a kinetic unit evaluates.

    Returns
    -------
    str
        ``"kelvin"`` or ``"celsius"``.
    """
    return temperature_scale(model.condition_units.get("T", "")) or "kelvin"


class KineticUnit(ModelTimeScaling, SizedUnit):
    """Mixin for a plant unit whose ``rhs`` evaluates a kinetic model.

    A consumer sets ``self.model`` and ``self.name`` and calls
    :meth:`_init_conditions` from its ``__post_init__``. Its ``rhs`` then builds
    the reaction term with :meth:`_reaction`, which is the model's canonical
    :meth:`~aquakin.core.model.CompiledModel.dCdt` (rate inputs clipped at zero
    when the model asks for it, each process throttled by the positivity
    limiter) scaled to the plant's time unit, and adds its own transport on top.
    A unit whose kinetics follow the plant temperature takes its rate conditions
    from :meth:`_operating_conditions`.

    A model with a ``T`` condition makes the unit's static temperature the plant
    parameter ``"<unit>.T"`` (K), read by :meth:`_static_conditions`. The plant
    keeps every temperature in kelvin; the unit's ``conditions`` are in the
    model's own units, and the model is handed ``T`` on its own scale
    (:func:`model_temperature_scale`), so a model whose ``T`` is in degrees
    Celsius runs at the plant's temperature. It sets the
    kinetics only where nothing else does: a temperature carried by the inflow
    or a heat-balance state takes precedence (:meth:`_operating_conditions`),
    and a unit held at its static conditions (the heated digester, the SBR)
    always runs at it.
    """

    # Declared, not stored: the consuming unit's own fields.
    name: str
    input_ports: list[str]
    conditions: dict[str, float]

    #: Whether the unit gives a gas phase the model carries as states a volume of
    #: its own and keeps it out of the liquid outlet. Only then can it run such a
    #: model (``adm1``); any other unit is refused it.
    keeps_model_headspace = False

    def _init_conditions(self, conditions: Mapping[str, float]) -> None:
        """Check ``conditions`` covers the model, as :attr:`_condition_arrays` does.

        ``conditions`` is the unit's ``conditions`` setting, plus any value the
        unit fills in for a condition that setting leaves out (the digesters'
        model defaults); the fill-ins are kept, and the setting is read live, so
        an edit to it (``unit.conditions["T"] = 283.15``) takes effect.

        Raises
        ------
        ValueError
            If a condition the model requires is not in ``conditions``, the
            unit's ``conditions`` set one the model does not declare, or the
            model carries a headspace the unit does not keep.
        """
        self._condition_fill = {k: v for k, v in conditions.items() if k not in self.conditions}
        _ = self._condition_arrays  # built now, so a missing condition is refused here

    @property
    def _condition_arrays(self) -> dict[str, jnp.ndarray]:
        """The rate-call arrays of the unit's live conditions.

        Each condition the model declares is broadcast to a length-1 array so
        the rate functions index it with ``loc_idx=0``, the same convention as
        :class:`~aquakin.BatchReactor`; ``T`` is held in kelvin, as every plant
        temperature is. Rebuilt when ``conditions`` or ``model`` is edited
        (:func:`~aquakin.plant.derived.derived`).

        Raises
        ------
        ValueError
            If a condition the model requires is not in the conditions, or
            ``conditions`` sets one the model does not declare.
        """
        conditions = {**self._condition_fill, **self.conditions}
        return derived(
            self,
            "_condition_memo",
            (self.model, conditions),
            lambda: self._build_condition_arrays(conditions),
        )

    def _build_condition_arrays(self, conditions: Mapping[str, float]) -> dict[str, jnp.ndarray]:
        """:attr:`_condition_arrays` of ``conditions``, checked against the model:
        each condition it requires is given, and the unit's ``conditions`` set
        none it does not declare, each temperature on the scale its condition
        declares (a value the unit fills in from the model's defaults is not
        checked)."""
        owner = f"{type(self).__name__} '{self.name}'"
        self._refuse_model_headspace(owner)
        missing = sorted(set(self.model.conditions_required) - set(conditions))
        if missing:
            raise ValueError(
                f"{owner} is missing required condition "
                f"values for: {missing}. Provided: {sorted(conditions)}"
            )
        refuse_undeclared_conditions(self.conditions, self.model.conditions_required, owner)
        refuse_conditions_on_other_scale(self.model.condition_units, self.conditions, owner)
        arrays = {
            cname: jnp.asarray([float(conditions[cname])])
            for cname in self.model.conditions_required
        }
        if "T" in arrays:
            # Held in kelvin, as every plant temperature is.
            arrays["T"] = jnp.asarray([float(to_kelvin(float(conditions["T"]), self._T_scale))])
        return arrays

    def _refuse_model_headspace(self, owner: str) -> None:
        """Refuse a model that carries its gas phase as states, unless the unit
        keeps it (:attr:`keeps_model_headspace`). Such a model scales the gas it
        transfers by liquid and headspace volumes a digester sets from its own
        size; in another unit they are the model's defaults, so the gas comes out
        too large by their ratio, and the headspace leaves with the liquid."""
        phases = self.model.species_phases
        gases = [sp for sp in self.model.species if phases[sp] == "gas"]
        if gases and not self.keeps_model_headspace:
            raise ValueError(
                f"{owner} cannot run model '{self.model.name}', which carries a headspace "
                f"({', '.join(gases)}): the gas would be computed for the model's own volumes, "
                "not the unit's. Use an ADM1DigesterUnit."
            )

    @property
    def _T_scale(self) -> str:
        """The scale of the model's ``T`` condition (:func:`model_temperature_scale`)."""
        return model_temperature_scale(self.model)

    def _model_T(self, T_kelvin):
        """A temperature in kelvin on the scale of the model's ``T`` condition."""
        return from_kelvin(T_kelvin, self._T_scale)

    def static_temperature_K(self, params=None):
        """The unit's static operating temperature in kelvin, at its ``T``
        parameter in ``params`` (its own when ``None``); ``None`` when the
        model has no ``T`` condition."""
        if "T" not in self._condition_arrays:
            return None
        return self._setting("T", params)

    def _setpoint_values(self) -> dict[str, float | str]:
        """The other parameters, then the static temperature ``T`` when the model
        has a ``T`` condition."""
        values = super()._setpoint_values()
        if "T" in self._condition_arrays:
            # Through NumPy: a concrete array indexed inside a trace is staged.
            values["T"] = float(np.asarray(self._condition_arrays["T"])[0])
        return values

    def _static_conditions(self, params=None) -> dict:
        """The static condition arrays for the model, the temperature at the
        unit's ``T`` parameter in ``params`` (its own when ``None``), on the
        model's scale."""
        T = self.static_temperature_K(params)
        if T is None:
            return self._condition_arrays
        return {**self._condition_arrays, "T": jnp.reshape(self._model_T(T), (1,))}

    def _operating_conditions(self, inputs: dict[str, Stream], signals: dict | None, params=None):
        """The rate conditions at the unit's operating temperature.

        The operating temperature is, in order: the temperature the plant hands
        the unit through the control-signal bus (its own lagged temperature
        state under a heat-balance temperature model); else the flow-weighted
        inlet temperature (the algebraic default: the well-mixed tank is at its
        inlet temperature, with no thermal lag); else none, and the static
        conditions (:meth:`_static_conditions` at ``params``) stand. It
        replaces the ``T`` condition when the model has one.

        Returns
        -------
        conditions : dict[str, jnp.ndarray]
            The condition arrays for the rate call.
        T : jnp.ndarray or float or None
            The operating temperature, else the static ``T`` condition (``None``
            when there is neither), in kelvin -- the temperature an aeration
            correction uses.
        """
        T_op = None if signals is None else signals.get(OPERATING_T_SIGNAL)
        if T_op is None:
            T_op = mixed_scalars(inputs, self.input_ports, keys=("T",)).get("T")
        if T_op is None:
            T_static = self.static_temperature_K(params)
            if T_static is None:
                T_static = self.conditions.get("T")
            return self._static_conditions(params), T_static
        if "T" in self._condition_arrays:
            return {**self._condition_arrays, "T": jnp.reshape(self._model_T(T_op), (1,))}, T_op
        return self._condition_arrays, T_op

    def _reaction_conditions(
        self, inputs: dict[str, Stream], signals: dict | None, params=None
    ) -> dict:
        """The conditions this unit's ``rhs`` evaluates its reaction term at, at
        the unit's parameter vector ``params``.

        The operating conditions (:meth:`_operating_conditions`) by default; a
        unit held at its static conditions (the heated digester, the SBR)
        overrides this, and its ``rhs`` reads it too. The mass balance's reaction
        integral calls it with the inputs and signals the solve's ``rhs`` saw, so
        it integrates the reaction the unit integrated.
        """
        return self._operating_conditions(inputs, signals, params)[0]

    def _reaction(self, C: jnp.ndarray, params: jnp.ndarray, conditions: dict) -> jnp.ndarray:
        """The reaction term ``model.dCdt`` at ``C``, per the plant's time unit."""
        return self._scale_rates(self.model.dCdt(C, params, conditions, 0))

    # ----- the mass balance's reaction contract (units.ReactionBalanceUnit) -----
    #: Components whose reaction loss leaves as gas: an activated-sludge reactor
    #: reduces nitrate to N₂ (N) and oxidizes COD with it or with oxygen (COD).
    reaction_gas_components: frozenset = frozenset({"COD", "N"})

    def reaction_term(
        self,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None,
    ) -> jnp.ndarray:
        """The reaction term the unit's ``rhs`` adds, at the conditions it used.

        Parameters
        ----------
        state : jnp.ndarray
            The unit's state; its leading ``n_species`` entries are the
            concentrations the reaction sees (any trailing non-species state,
            such as an MBR's fouling resistance, is not).
        inputs : dict[str, Stream]
            The unit's input streams, as the plant's RHS assembly hands them.
        params : jnp.ndarray
            The unit's parameter vector.
        signals : dict or None
            The control-signal bus.

        Returns
        -------
        jnp.ndarray
            ``dC/dt`` from the reactions, shape ``(n_species,)``, per the
            plant's time unit.
        """
        return self._reaction(*self.reaction_point(state, inputs, params, signals))

    def reaction_point(
        self,
        state: jnp.ndarray,
        inputs: dict[str, Stream],
        params: jnp.ndarray,
        signals: dict | None,
    ) -> tuple[jnp.ndarray, jnp.ndarray, dict]:
        """Where the unit's ``rhs`` evaluates its model's rates
        (:class:`~aquakin.plant.units.ProcessRateUnit`).

        Parameters
        ----------
        state, inputs, params, signals
            As :meth:`reaction_term`.

        Returns
        -------
        tuple
            ``(C, params, conditions)``: the concentrations the reaction sees,
            the parameter vector and the condition arrays, as
            :meth:`reaction_term` passes them to ``model.dCdt``.
        """
        C = state[: self.model.n_species]
        return C, params, self._reaction_conditions(inputs, signals, params)

    def reaction_temperature_K(self, inputs: dict[str, Stream], signals: dict | None, params):
        """The temperature the unit's ``rhs`` evaluates its kinetics at
        (:meth:`_reaction_conditions`' ``T``), in kelvin.

        Parameters
        ----------
        inputs : dict[str, Stream]
            The unit's input streams, as the plant's RHS assembly hands them.
        signals : dict or None
            The control-signal bus.
        params : jnp.ndarray
            The unit's parameter vector.

        Returns
        -------
        jnp.ndarray or None
            The temperature (K), a scalar; ``None`` when the model has no
            ``T`` condition.
        """
        T = self._reaction_conditions(inputs, signals, params).get("T")
        return None if T is None else to_kelvin(jnp.reshape(T, ()), self._T_scale)

    def reaction_volumes(self, state: jnp.ndarray, params: jnp.ndarray):
        """The volume each species' reaction term acts in: the unit's
        ``volume`` (:meth:`volume_at`) for every species.

        Parameters
        ----------
        state : jnp.ndarray
            The unit's state (unused: the volume is not a state).
        params : jnp.ndarray
            The unit's parameter vector.

        Returns
        -------
        jnp.ndarray
            Shape ``(n_species,)`` (m³).
        """
        return jnp.full(self.model.n_species, self.volume_at(params), dtype=float)


class AdjustableTemperatureUnit(KineticUnit):
    """A :class:`KineticUnit` whose static operating temperature can be set.

    Gives the unit :meth:`set_temperature`, so it satisfies the
    :class:`~aquakin.plant.units.TemperatureSettable` capability and
    :meth:`Plant.set_temperature <aquakin.plant.plant.Plant.set_temperature>`
    reaches it. A unit held at a fixed temperature (the heated digester) uses
    :class:`KineticUnit` alone, so the plant-wide call leaves it alone.
    """

    def set_temperature(self, temperature_K: float) -> None:
        """Set this reactor's static operating temperature (Kelvin).

        Updates the static ``T`` condition (and its rate-evaluation array) in
        place. The kinetics run at it only when no operating temperature reaches
        the unit: a temperature carried by its inflow, or its heat-balance
        temperature state, takes precedence (:meth:`_operating_conditions`;
        :meth:`Plant.set_temperature <aquakin.plant.plant.Plant.set_temperature>`
        gives the order). A no-op for a model that declares no ``T`` condition. The plant clears its compiled-
        solve cache after calling this; on a bare unit, rebuild any cached solve.
        """
        if "T" not in self.model.conditions_required:
            return
        refuse_temperature_on_other_scale(
            temperature_K,
            "kelvin",
            what=f"{type(self).__name__} '{self.name}': set_temperature's temperature",
        )
        self.conditions = {**self.conditions, "T": float(self._model_T(float(temperature_K)))}
