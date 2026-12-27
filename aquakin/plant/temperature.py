"""Selectable plant temperature models.

A plant's reactor temperature can be handled two ways, and the choice is a
``TemperatureModel`` strategy held by the :class:`~aquakin.plant.plant.Plant`:

- :class:`AlgebraicTemperature` (the default) -- temperature is *instantaneous*:
  each unit's outlet temperature is the flow-weighted mix of its inlets, with no
  thermal storage. A reactor runs its kinetics at its (flow-weighted) inlet
  temperature. This is the historic behaviour; it carries **zero** extra state
  and is a pure no-op (every existing plant and validated steady state is
  unchanged).

- :class:`HeatBalanceTemperature` -- each finite-volume liquid unit carries its
  temperature as a **dynamic state** governed by the completely-mixed first-order
  heat balance ``V dT/dt = Q_in (T_in - T)``, so the reactor temperature *lags*
  and *damps* the influent temperature. This is the BSM2 protocol's treatment
  (Jeppsson et al. 2007: "temperature dynamics in each reactor with a defined
  volume are modelled by a first-order system based on the heat content (T*V) of
  the wastewater ... except for the digester, for which the temperature is
  fixed"). It matters because plant recycles trap heat, so the effective thermal
  time constant ``V_total / Q_fresh`` can be hours -- comparable to diurnal
  forcing -- which an algebraic instantaneous model cannot represent.

The temperature states (if any) are appended as one contiguous block at the tail
of the flat plant state vector, mirroring the ``FlowSetpoint`` parameter-block
append: existing per-unit state slices keep their indices, so warm-starts and
``states_by_unit`` are unaffected. The plant orchestrates; the model supplies
the tracked-unit list, the initial temperatures, and the state derivative.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import jax.numpy as jnp

from aquakin.plant.sized import unit_volume
from aquakin.plant.streams import Stream, mixed_scalars, total_flow
from aquakin.plant.units import FixedVolumeUnit, StaticTemperatureUnit

# Reserved control-signal key under which the plant threads a unit's operating
# temperature (its lagged tank state, under a heat-balance model) into the unit's
# ``rhs``. A reactor reads it for its kinetics/aeration, falling back to the
# flow-weighted inlet temperature when absent (the algebraic default / standalone
# use). Lives here so both ``plant`` and the units can import it without a cycle.
OPERATING_T_SIGNAL = "__operating_T__"

# Reserved key under which :meth:`Plant._split_state` exposes the appended
# temperature-state block in the per-unit state map (not a real unit, so it is
# never iterated as one -- ``_unit_order`` does not contain it).
TEMPERATURE_KEY = "__temperature__"

# Default reference temperature (K) for a tracked unit that declares no operating
# temperature of its own (e.g. a clarifier). 15 degC is the BSM2 AS reference.
_DEFAULT_REF_T_K = 288.15


def _unit_reference_T(unit) -> jnp.ndarray:
    """The unit's declared static operating temperature (K), else the default.

    A kinetic unit gives its static temperature in kelvin
    (:class:`~aquakin.plant.units.StaticTemperatureUnit`); non-reactive volume
    units (clarifiers, settlers) have none, so fall back to the AS reference. Only used to seed the temperature state -- the heat balance
    relaxes it to the resolved inlet temperature within ``V/Q`` hours.

    Returns a 0-d array, never a Python ``float``: the plant builds its initial
    state inside a traced solve (``jax.jit``, ``jax.vmap``, ``aquakin.monte_carlo``),
    where the array operations below give a tracer that ``float`` cannot convert.
    """
    T = unit.static_temperature_K() if isinstance(unit, StaticTemperatureUnit) else None
    if T is None:
        return jnp.asarray(_DEFAULT_REF_T_K, dtype=float)
    return jnp.asarray(T, dtype=float).reshape(-1)[0]


def inlet_flow_temperature(inputs: dict[str, Stream]):
    """Inlet flow and flow-weighted inlet temperature of a unit's heat balance.

    Over the inlets that carry a temperature, the rule the unit mixers use
    (:func:`~aquakin.plant.streams.mixed_scalars`): a temperature-agnostic inlet
    brings no heat information, so it is left out of both rather than freezing
    the tank. The heat balance ``V dT/dt = Q_in (T_in - T)`` reads both.

    Parameters
    ----------
    inputs : dict[str, Stream]
        The unit's inlet streams by port.

    Returns
    -------
    Q_in : jnp.ndarray
        The total flow of the inlets that carry a temperature.
    T_in : jnp.ndarray or None
        Their flow-weighted temperature; ``None`` when no inlet carries one.
    """
    T_in = mixed_scalars(inputs, inputs, keys=("T",)).get("T")
    Q_in = total_flow(s.Q for s in inputs.values() if "T" in s.scalars)
    return (Q_in, T_in)


class TemperatureModel(ABC):
    """Strategy for how a plant resolves unit temperatures.

    Concrete models declare which units carry a temperature state, the initial
    values, and the state derivative. The base class derives ``state_size`` from
    :meth:`tracked_units` so a subclass need only implement the three methods.
    """

    @abstractmethod
    def tracked_units(self, plant) -> list[str]:
        """Names of units that carry a dynamic temperature state, in unit order."""

    def state_size(self, plant) -> int:
        """Length of the appended temperature-state block."""
        return len(self.tracked_units(plant))

    @abstractmethod
    def initial_state(self, plant) -> jnp.ndarray:
        """Initial temperatures (K) for the tracked units, shape ``(state_size,)``."""

    @abstractmethod
    def state_rhs(self, plant, temp_state, inlet_by_unit: dict, params=None) -> jnp.ndarray:
        """``dT/dt`` for the temperature block, shape ``(state_size,)``.

        Parameters
        ----------
        temp_state : jnp.ndarray
            Current temperatures of the tracked units (in ``tracked_units`` order).
        inlet_by_unit : dict
            ``{unit_name: (Q_in, T_in)}`` -- the flow and flow-weighted
            temperature of the inlets of each tracked unit that carry a
            temperature (a temperature-agnostic inlet is left out). ``T_in`` is
            ``None`` when no inlet carries one (the model then holds that state
            fixed).
        params : jnp.ndarray, optional
            The plant's parameter vector, from which a unit whose volume is a
            parameter is read (the built volumes when ``None``).
        """


class AlgebraicTemperature(TemperatureModel):
    """Instantaneous flow-weighted temperature (the default, historic behaviour).

    Carries no state and overrides nothing -- units self-compute their outlet
    temperature from their inlets exactly as before, so a plant using this model
    is byte-for-byte identical to the pre-``TemperatureModel`` plant.
    """

    def tracked_units(self, plant) -> list[str]:
        return []

    def initial_state(self, plant) -> jnp.ndarray:
        return jnp.zeros((0,))

    def state_rhs(self, plant, temp_state, inlet_by_unit: dict, params=None) -> jnp.ndarray:
        return jnp.zeros((0,))


class HeatBalanceTemperature(TemperatureModel):
    """Per-unit dynamic temperature via a completely-mixed first-order heat balance.

    Every finite-volume liquid unit (one exposing a positive ``volume``) that is
    not temperature-fixed (the heated digester sets ``temperature_fixed = True``)
    carries its temperature as a state with ``V dT/dt = Q_in (T_in - T)``. The
    unit's reactor kinetics then run at this lagged tank temperature rather than
    the instantaneous inlet temperature, and its outlet stream leaves at it.
    """

    def tracked_units(self, plant) -> list[str]:
        order = getattr(plant, "_unit_order", None) or list(plant.units)
        tracked = []
        for name in order:
            unit = plant.units[name]
            if not isinstance(unit, FixedVolumeUnit) or float(unit.volume) <= 0.0:
                continue
            if getattr(unit, "temperature_fixed", False):
                continue
            tracked.append(name)
        return tracked

    def initial_state(self, plant) -> jnp.ndarray:
        names = self.tracked_units(plant)
        if not names:
            return jnp.zeros((0,))
        return jnp.stack([_unit_reference_T(plant.units[n]) for n in names])

    def state_rhs(self, plant, temp_state, inlet_by_unit: dict, params=None) -> jnp.ndarray:
        # The tracked-unit list is fixed for the plant's lifetime, so read the
        # one the plant built at layout time rather than rebuilding it here.
        names = plant._temperature_units
        if not names:
            return jnp.zeros((0,))
        volumes = [unit_volume(plant, name, params) for name in names]
        deriv = []
        for i, name in enumerate(names):
            Q_in, T_in = inlet_by_unit.get(name, (None, None))
            T = temp_state[i]
            if T_in is None or Q_in is None:
                # No inlet carries a temperature: hold the state fixed.
                deriv.append(jnp.zeros(()))
                continue
            deriv.append((Q_in / volumes[i]) * (T_in - T))
        return jnp.stack(deriv)
