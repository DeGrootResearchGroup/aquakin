"""The oxygen transfer a solved plant's aerated tanks delivered, and its energy.

Each tank's kLa is rebuilt at every saved time: the fixed ``kla`` of an
open-loop tank, the controller's manipulated signal under DO control, or the
active phase's kLa of an SBR. Its volume is rebuilt the same way: a tank's fixed
volume, or the liquid volume of a tank whose level varies. The aeration energy
is computed on them, by the blower model of an
:class:`~aquakin.plant.aeration_system.AerationSystem` or by the benchmark
correlation ``AE = S_sat·V·kLa/1800``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from aquakin.plant._constants import per_day
from aquakin.plant.aeration_system import blower_airflow_total, blower_energy
from aquakin.plant.balance import unit_terms
from aquakin.plant.metrics import aeration_energy
from aquakin.plant.sized import unit_volume
from aquakin.plant.units import FixedVolumeUnit

#: The dissolved-oxygen saturation of the benchmark aeration energy (g O₂/m³).
DO_SATURATION = 8.0


def mixed_reactors(plant) -> list:
    """The activated-sludge reactors (anoxic and aerated), in plant order.

    The :class:`~aquakin.plant.cstr.AerationUnit` units: CSTRs, MBRs, IFAS
    tanks and SBRs. They are mechanically mixed when unaerated, so the
    mixing-energy term needs the full set, not just the aerated tanks -- hence
    ``require_volume=False`` (an SBR has no fixed volume).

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

    Each tank's kLa is its :meth:`~aquakin.plant.cstr.AerationUnit.oxygen_kla`
    at the saved time,
    read on the oxygen species its own ``Aeration`` names (so a model calling
    oxygen ``SO2`` works as well as ASM1's ``SO``): 0 for an anoxic tank, the
    control signal times the tank's gain under DO control (via
    :meth:`Plant.signals_at`), the active phase's kLa for an SBR, otherwise the
    open-loop ``kLa``, read from the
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
    controlled = any(unit.required_signals for unit in units)
    if not controlled and not any(unit.time_phased for unit in units):
        # Every tank's kLa is fixed: one constant row, tiled over time.
        row = jnp.stack(
            [
                jnp.asarray(unit.oxygen_kla(process_water=process_water, params=p), dtype=float)
                for unit, p in zip(units, unit_params, strict=True)
            ]
        )
        return jnp.broadcast_to(row, (n_t, len(tanks)))

    # Closed-loop DO control: the manipulated kLa comes from the control signal,
    # reconstructed per saved state; an SBR's from the phase at the saved time.
    # vmap it over all times in one sweep instead of a per-step Python call.
    def _row(t_i, state_row):
        sig = plant.signals_at(t_i, state_row, params) if controlled else None
        return jnp.stack(
            [
                jnp.asarray(
                    unit.oxygen_kla(sig, process_water=process_water, params=p, t=t_i),
                    dtype=float,
                )
                for unit, p in zip(units, unit_params, strict=True)
            ]
        )

    return jax.vmap(_row)(jnp.asarray(solution.t_native), jnp.asarray(solution.state))


def _delivered_oxygen_kla_term(unit, t, state, inputs, signals, params):
    """A tank's delivered oxygen kLa, for :func:`~aquakin.plant.balance.unit_terms`."""
    return unit.delivered_oxygen_kla(inputs, signals, params, t)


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


def tank_volumes(plant, solution, params, tanks) -> jnp.ndarray:
    """Each tank's liquid volume (m³): ``(n_tanks,)`` when every tank has a
    fixed volume, else ``(n_t, n_tanks)`` over the saved times.

    A tank with a fixed volume (:class:`~aquakin.plant.units.FixedVolumeUnit`)
    reads it from ``params`` (:func:`~aquakin.plant.sized.unit_volume`), and is
    a constant column of the history; a tank whose level varies (an SBR) reads
    its declared ``"liquid"`` compartment volume from its saved states. The metric kernels take either shape.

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
        The volumes, shape ``(len(tanks),)`` or ``(n_t, len(tanks))``.

    Raises
    ------
    TypeError
        When a tank has neither a fixed nor a liquid volume.
    """
    units = [plant.units[n] for n in tanks]
    if all(isinstance(unit, FixedVolumeUnit) for unit in units):
        return jnp.asarray([float(unit_volume(plant, n, params)) for n in tanks])
    n_t = solution.t.shape[0]
    params_full = plant.default_parameters() if params is None else plant._coerce_params(params)
    columns = []
    for name, unit in zip(tanks, units, strict=True):
        if isinstance(unit, FixedVolumeUnit):
            columns.append(jnp.full((n_t,), float(unit_volume(plant, name, params))))
        elif "liquid" in unit.state_layout().compartments:
            p = plant._params_for_unit(name, params_full)
            volumes = unit.compartment_volumes
            states = jnp.asarray(solution.unit_state(name))
            columns.append(jax.vmap(lambda row, v=volumes, q=p: v(row, q)["liquid"])(states))
        else:
            raise TypeError(
                f"'{name}' has neither a fixed volume nor a liquid volume, so its "
                "aeration and mixing energy cannot be computed."
            )
    return jnp.stack(columns, axis=1)


def mixed_volumes(plant, solution, params, tanks) -> jnp.ndarray:
    """The volume of each tank that is stirred while it is not aerated (m³):
    :func:`tank_volumes`, times each tank's
    :meth:`~aquakin.plant.cstr.AerationUnit.mechanically_mixed` at each saved
    time when a tank's mixing follows phases (an SBR left quiescent to settle).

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
        Shape ``(len(tanks),)`` when every tank has a fixed volume and is always
        mixed, else ``(n_t, len(tanks))``.
    """
    volumes = tank_volumes(plant, solution, params, tanks)
    units = [plant.units[n] for n in tanks]
    if not any(unit.time_phased for unit in units):
        return volumes
    t = jnp.asarray(solution.t_native)
    mixed = jnp.stack(
        [jax.vmap(unit.mechanically_mixed)(t) for unit in units], axis=1
    )  # (n_t, n_tanks)
    return volumes * mixed


def plant_aeration_energy(
    plant, solution, params, t, reactors, aeration_system, do_saturation, *, time_unit=None
):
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
        The solution's times, shape ``(n_t,)``.
    reactors : sequence of str
        The tanks, by unit name (:func:`tank_volumes` reads their volumes).
    aeration_system : AerationSystem or None
        The blowers; ``None`` for the benchmark correlation.
    do_saturation : float
        The dissolved-oxygen saturation of the correlation (g O₂/m³).
    time_unit : str, optional
        The time unit of the plant's kLa; ``None`` (default) for days.

    Returns
    -------
    tuple
        ``(energy, air_flow, kla)``: the time-averaged energy (kWh/d), the
        time-averaged air flow (m³/d, ``None`` without an
        ``aeration_system``) and :func:`kla_history`'s clean-water kLa, per day.
    """
    kla_hist = kla_history(plant, solution, params, reactors)
    kla_hist = jnp.asarray(per_day(kla_hist, time_unit))
    volumes = tank_volumes(plant, solution, params, reactors)
    if aeration_system is not None:
        AE = blower_energy(t, kla_hist, volumes, aeration_system)
        air_flow = blower_airflow_total(t, kla_hist, volumes, aeration_system)
    else:
        delivered = delivered_kla_history(plant, solution, params, reactors)
        AE = aeration_energy(t, delivered, volumes, saturation=do_saturation, time_unit=time_unit)
        air_flow = None
    return AE, air_flow, kla_hist
