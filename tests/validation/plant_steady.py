"""Steady states of a validated plant whose waste flow holds a measured solids level.

Full-scale validations (``test_asm2d_tud_hardenberg.py``, ``test_asm2d_tud_holten.py``)
run a plant at steady state on its averaged inputs, with the waste flow set so
that one tank's solids sit at the level the operators held. The waste flow is
found by the secant method, each steady state warm-started from the last: only
plant parameters change, so nothing recompiles.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Steady:
    """A steady state that holds the controlled solids at their target."""

    q_waste: float
    state: object
    streams: dict


def model_parameters(model, values):
    """``model``'s default parameters with the constants ``values``."""
    params = model.default_parameters()
    for name, value in values.items():
        params = params.at[model.param_index[name]].set(value)
    return params


def oxygen_species(model):
    """``model``'s dissolved oxygen: ``SO2`` in the plant-wide levels, else ``SO``."""
    return "SO2" if "SO2" in model.species else "SO"


def total_phosphorus(model, C, values):
    """Total phosphorus (g P/m3) of a stream of ``model`` whose constants are
    the defaults with ``values``: each species' P content at those constants."""
    contents = model.composition(params=model_parameters(model, values))
    weights = np.array([float(contents[s].get("P", 0.0)) for s in model.species])
    return float(np.asarray(C) @ weights)


def with_values(plant, model, values, temperature_c):
    """The plant's default parameters with the model constants ``values`` and
    every tank at ``temperature_c``."""
    params = plant.default_parameters()
    for name, value in values.items():
        params = params.at[plant.parameter_index(f"{model.name}.{name}")].set(value)
    for name in plant.parameter_names():
        if name.endswith(".T") and not name.startswith(f"{model.name}."):
            params = params.at[plant.parameter_index(name)].set(273.15 + temperature_c)
    return params


def steady_holding(plant, params, *, set_waste, measured, target, tolerance, q_waste, y0=None, max_steps=12):
    """
    The steady state whose waste flow holds ``measured`` at ``target``.

    Parameters
    ----------
    plant : Plant
    params : array
        The plant parameters, the waste flow aside.
    set_waste : callable
        ``set_waste(params, q)`` -> the parameters at waste flow ``q`` (m3/d).
    measured : callable
        ``measured(streams)`` -> the controlled quantity of a steady state.
    target, tolerance : float
        The level held, and how closely (same units).
    q_waste : float
        The first waste flow tried (m3/d).
    y0 : array, optional
        A state to start the first steady-state solve from.
    max_steps : int
        Secant steps before giving up.

    Returns
    -------
    Steady

    Raises
    ------
    RuntimeError
        If a steady state does not converge, or the waste flow is not found in
        ``max_steps``.
    """

    def offset(q):
        nonlocal y0
        p = set_waste(params, q)
        steady = plant.steady_state(p, y0, tol=1e-8)
        if not bool(steady.converged):
            raise RuntimeError(f"the steady state at a waste flow of {q:g} m3/d did not converge")
        y0 = steady.state
        streams = plant.outputs_at(0.0, steady.state, p)
        return measured(streams) - target, steady.state, streams

    q0, q1 = q_waste, q_waste * 1.1
    f0, _, _ = offset(q0)
    for _ in range(max_steps):
        f1, state, streams = offset(q1)
        if abs(f1) < tolerance:
            return Steady(q1, state, streams)
        q0, q1, f0 = q1, q1 - f1 * (q1 - q0) / (f1 - f0), f1
    raise RuntimeError(f"no waste flow held the controlled solids at {target:g} in {max_steps} steps")
