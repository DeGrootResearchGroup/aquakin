"""Steady states of a validated plant whose waste flow holds a measured solids level.

Full-scale validations (``test_asm2d_tud_hardenberg.py``, ``test_asm2d_tud_holten.py``)
run a plant at steady state on its averaged inputs, with the waste flow set so
that one tank's solids sit at the level the operators held. The waste flow is
found by the secant method, each steady state warm-started from the last: only
plant parameters change, so nothing recompiles.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import numpy as np
from scipy.linalg import lu_factor, lu_solve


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


#: A biomass this small everywhere (g COD/m3) is absent, not a trace.
ABSENT = 1e-20


@dataclass
class ImplicitEuler:
    """The plant run forward by implicit Euler with step doubling.

    For the slow approach to a steady state from a start far from it, where
    ``plant.solve`` takes too many steps: an oxygen controller's integral state
    settles from zero in minutes, and here it does not limit the step (every
    state that is not a concentration is solved for but left out of the error).
    It is a first-order method: use it to reach a state, not for a trajectory.
    A biomass that is ``ABSENT`` from every tank at the start stays absent:
    rounding in the linear solves otherwise seeds it, and over a long run it can
    grow into a different steady state.
    One instance compiles once for its plant; ``at_tolerances`` shares it.
    """

    plant: object
    rtol: float = 1e-2
    atol: float = 1e-1
    max_steps: int = 5000
    _rhs: Callable = field(init=False, repr=False)
    _jacobian: Callable = field(init=False, repr=False)

    def __post_init__(self):
        def rhs(y, params):
            return self.plant.derivative(y, params)

        self._rhs = jax.jit(rhs)
        self._jacobian = jax.jit(jax.jacfwd(rhs))

    def at_tolerances(self, rtol, atol):
        """The same run at other tolerances, sharing what this one compiled."""
        other = copy.copy(self)
        other.rtol, other.atol = rtol, atol
        return other

    def _step(self, y, h, jacobian, params):
        """One step of ``h`` from ``y``, or None if Newton does not converge or
        reaches a state whose rates are not finite."""
        factors = lu_factor(np.eye(y.size) - h * jacobian)
        new, last = y.copy(), np.inf
        for iteration in range(12):
            residual = y + h * np.asarray(self._rhs(new, params)) - new
            if not np.all(np.isfinite(residual)):
                return None
            change = lu_solve(factors, residual)
            new = new + change
            size = np.max(np.abs(change) / (self.atol + self.rtol * np.abs(new)))
            if size < 0.05:
                return new
            if not np.isfinite(size) or (iteration > 2 and size > 2.0 * last):
                return None
            last = size
        return None

    def __call__(self, params, y0, days, h=1e-5):
        """The state after ``days`` from ``y0``, starting with a step of ``h`` days.

        Raises
        ------
        RuntimeError
            If ``max_steps`` do not reach ``days``.
        """
        y, t = np.array(y0, dtype=float), 0.0
        absent = self._absent(y)
        y[absent] = 0.0
        reactors = {i for r in self.plant.activated_sludge_reactors() for i in self._index(r, y.size)}
        counted = np.array([i in reactors for i in range(y.size)])
        for _ in range(self.max_steps):
            h = min(h, days - t)
            jacobian = np.asarray(self._jacobian(y, params))
            whole = self._step(y, h, jacobian, params)
            half = None if whole is None else self._step(y, h / 2, jacobian, params)
            halves = None if half is None else self._step(half, h / 2, jacobian, params)
            if halves is None:
                h *= 0.25
                continue
            scale = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(halves))
            error = np.max(np.abs(whole - halves)[counted] / scale[counted])
            if error <= 1.0:
                y, t = halves, t + h
                y[absent] = 0.0
                if t >= days * (1.0 - 1e-12):
                    return y
            h *= np.clip(0.8 * max(error, 1e-6) ** -0.5, 0.2, 4.0)
        raise RuntimeError(f"{self.max_steps} steps reached {t:.4g} of {days:g} days")

    def _absent(self, y):
        """The states of every biomass that is ``ABSENT`` in all the reactors."""
        states = {}
        for reactor in self.plant.activated_sludge_reactors():
            index, model = self._index(reactor, y.size), self.plant.units[reactor].model
            for population in model.populations:
                states.setdefault(population.biomass, []).append(index[model.species_index[population.biomass]])
        absent = [i for indices in states.values() if np.all(np.abs(y[indices]) <= ABSENT) for i in indices]
        return np.array(absent, dtype=int)

    def _index(self, unit, size):
        return np.asarray(self.plant.states_by_unit(np.arange(size))[unit], dtype=int)


def steady_holding(
    plant, params, *, set_waste, measured, target, tolerance, q_waste, y0=None, max_steps=12, settle=None
):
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
    settle : callable, optional
        ``settle(params, state)`` -> the state each steady-state solve starts
        from (an ``ImplicitEuler`` run), for a start too far from the root.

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
        if settle is not None:
            y0 = settle(p, y0)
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
