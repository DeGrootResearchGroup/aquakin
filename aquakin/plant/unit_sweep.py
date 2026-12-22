"""What every unit reads at one instant: the plant's stream sweep and signal bus.

:func:`unit_sweep` is the one evaluation of a plant's streams and signals at a
time and state. The right-hand side reads each unit's inputs and signals from
it (``Plant._unit_inputs_and_signals``), and the mass balance reads the same
sweep, so the balance sees each unit's inputs, signals and outlets as the solve
did.
"""

from __future__ import annotations

from typing import NamedTuple

from aquakin.plant.temperature import OPERATING_T_SIGNAL


class UnitSweep(NamedTuple):
    """The plant's streams and signals at one instant.

    Attributes
    ----------
    outputs : dict
        ``{(unit, port): Stream}``, every unit's resolved output.
    inputs : dict
        ``{unit: {port: Stream}}``, each unit's converged input streams.
    signals : dict
        ``{unit: signals}``, the signal bus each unit's ``rhs`` receives (with
        its operating temperature under ``OPERATING_T_SIGNAL`` when a
        heat-balance temperature model tracks it).
    temperatures : dict
        ``{unit: temperature}`` for the heat-balance-tracked units (empty
        otherwise).
    """

    outputs: dict
    inputs: dict
    signals: dict
    temperatures: dict


def unit_sweep(
    plant, t, states, params_full, design=None, recycle_map=None, flow_map=None
) -> UnitSweep:
    """The plant's streams and signals at one instant, as its ``rhs`` reads them.

    Computes the control-signal bus from the states (before the sweep, so a
    feedback-dosing unit reads its dose flow while its output is computed),
    resolves the influent + recycle streams and the output sweep, and
    collects each unit's converged input streams. Under a heat-balance
    temperature model a reactor's operating temperature (its lagged tank
    state) joins its signals under the reserved ``OPERATING_T_SIGNAL`` key.

    Parameters
    ----------
    plant : Plant
        The plant, with its state and parameter layouts built.
    t : jnp.ndarray
        Time (the plant's native unit).
    states : dict
        ``{unit: state}``, the split plant state.
    params_full : jnp.ndarray
        The full plant parameter vector.
    design : dict, optional
        Influent overrides (``Plant._resolve_streams``).
    recycle_map, flow_map : optional
        The cached recycle and flow maps, or ``None`` to probe them.

    Returns
    -------
    UnitSweep
    """
    signals = plant._compute_signals(t, states, params_full)
    all_outputs, streams = plant._resolve_streams(
        t,
        states,
        params_full,
        signals=signals,
        design=design,
        recycle_map=recycle_map,
        flow_map=flow_map,
    )
    inputs_by_unit = {
        name: plant._collect_inputs(name, all_outputs, streams, states, params_full)
        for name in plant._unit_order
    }
    temp_by_unit = plant._temperatures_by_unit(states)
    signals_by_unit = {
        name: ({**signals, OPERATING_T_SIGNAL: temp_by_unit.get(name)} if temp_by_unit else signals)
        for name in plant._unit_order
    }
    return UnitSweep(all_outputs, inputs_by_unit, signals_by_unit, temp_by_unit)
