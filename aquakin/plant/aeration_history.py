"""The oxygen transfer a solved plant's aerated tanks delivered, and its energy.

Each tank's kLa is rebuilt at every saved time: the fixed ``kla`` of an
open-loop tank, or the controller's manipulated signal under DO control. The
aeration energy is computed on it, by the blower model of an
:class:`~aquakin.plant.aeration_system.AerationSystem` or by the benchmark
correlation ``AE = S_sat·V·kLa/1800``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aquakin.plant.aeration_system import blower_airflow_total, blower_energy
from aquakin.plant.balance import unit_terms
from aquakin.plant.metrics import aeration_energy
from aquakin.plant.sized import unit_volume

#: The dissolved-oxygen saturation of the benchmark aeration energy (g O₂/m³).
DO_SATURATION = 8.0


def mixed_reactors(plant) -> list:
    """The activated-sludge reactor CSTRs (anoxic and aerated), in plant order.

    Identified by the CSTR-only ``aeration`` attribute (the digester and other
    units lack it). All of them are mechanically mixed when unaerated, so the
    mixing-energy term needs the full set, not just the aerated tanks -- hence
    ``require_volume=False`` (an MBR-style reactor need not declare a volume).

    Parameters
    ----------
    plant : Plant
        The plant.

    Returns
    -------
    list of str
        The reactors' unit names.
    """
    return plant.activated_sludge_reactors(require_volume=False)


def kla_history(plant, solution, params, tanks, *, process_water=False) -> jnp.ndarray:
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

    Parameters
    ----------
    plant : Plant
        The plant that was solved.
    solution : PlantSolution
        The solution.
    params : array_like or None
        The run's parameter vector; ``None`` for the plant's defaults.
    tanks : sequence of str
        The tanks, by unit name.
    process_water : bool, optional
        Multiply by each tank's ``alpha``. Default ``False``.

    Returns
    -------
    jnp.ndarray
        The kLa, shape ``(n_t, len(tanks))``, per the plant's time unit.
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


def delivered_kla_history(plant, solution, params, tanks) -> jnp.ndarray:
    """Each reactor's delivered (process) oxygen kLa at every saved time,
    ``(n_t, n_tanks)``: the clean-water kLa of :func:`kla_history` times
    ``alpha`` and, for a tank with the aeration temperature correction on,
    ``kla_theta**(T - ref_T)`` at its operating temperature in the solve.

    Without a temperature-corrected tank the factor is ``alpha`` alone, so the
    history is ``kla_history(..., process_water=True)``, which needs no stream
    reconstruction; otherwise each tank's operating temperature is rebuilt from
    the inputs the solve handed it (:func:`~aquakin.plant.balance.unit_terms`).

    Parameters
    ----------
    plant : Plant
        The plant that was solved.
    solution : PlantSolution
        The solution.
    params : array_like or None
        The run's parameter vector; ``None`` for the plant's defaults.
    tanks : sequence of str
        The tanks, by unit name.

    Returns
    -------
    jnp.ndarray
        The delivered kLa, shape ``(n_t, len(tanks))``.
    """
    units = [plant.units[n] for n in tanks]
    if not any(unit.kla_temperature_corrected for unit in units):
        return kla_history(plant, solution, params, tanks, process_water=True)
    params = plant.default_parameters() if params is None else params
    per_unit = unit_terms(plant, solution, params, list(tanks), _delivered_oxygen_kla_term)
    return jnp.stack([jnp.asarray(per_unit[n], dtype=float) for n in tanks], axis=1)


def plant_aeration_energy(plant, solution, params, t, reactors, aeration_system, do_saturation):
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

    Parameters
    ----------
    plant : Plant
        The plant that was solved.
    solution : PlantSolution
        The solution.
    params : array_like or None
        The run's parameter vector; ``None`` for the plant's defaults.
    t : jnp.ndarray
        The solution's times, in days, shape ``(n_t,)``.
    reactors : sequence of str
        The tanks, by unit name; each declares a ``volume``.
    aeration_system : AerationSystem or None
        The blowers; ``None`` for the benchmark correlation.
    do_saturation : float
        The dissolved-oxygen saturation of the correlation (g O₂/m³).

    Returns
    -------
    tuple
        ``(energy, air_flow, kla)``: the time-averaged energy (kWh/d), the
        time-averaged air flow (m³/d, ``None`` without an
        ``aeration_system``) and :func:`kla_history`'s clean-water kLa.
    """
    kla_hist = kla_history(plant, solution, params, reactors)
    volumes = jnp.asarray([float(unit_volume(plant, n, params)) for n in reactors])
    if aeration_system is not None:
        AE = blower_energy(t, kla_hist, volumes, aeration_system)
        air_flow = blower_airflow_total(t, kla_hist, volumes, aeration_system)
    else:
        delivered = delivered_kla_history(plant, solution, params, reactors)
        AE = aeration_energy(t, delivered, volumes, saturation=do_saturation)
        air_flow = None
    return AE, air_flow, kla_hist
