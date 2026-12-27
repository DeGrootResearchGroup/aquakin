"""Constrained design optimization.

:func:`optimize_design` minimises (or maximises) an objective over a bounded
design space subject to inequality :class:`Constraint`\\ s, using autodiff
gradients through a gradient-based constrained NLP solver (SciPy). The objective
and each constraint share the ``fn(x) -> scalar`` contract of
:func:`aquakin.monte_carlo` -- they build the params / initial state and run the
solve themselves -- and must be JAX-differentiable, since their gradients are
taken by autodiff and handed to the optimizer. Quasi-random multistart draws its
starts from the shared :mod:`aquakin.integrate._qmc` unit sampler.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from aquakin.integrate._qmc import _unit_sample

# --- Constrained design optimization -----------------------------------------


@dataclass
class Constraint:
    """An inequality constraint on a design optimization.

    ``fn(x)`` (a scalar function of the design vector, e.g. an effluent
    concentration or a total-nitrogen metric) must satisfy ``lower <= fn(x) <=
    upper``. Give an ``upper`` (a permit ceiling), a ``lower`` (a floor), or
    both. ``fn`` should be JAX-differentiable -- its gradient is taken by autodiff
    and handed to the optimizer.
    """

    fn: Callable
    upper: float | None = None
    lower: float | None = None
    name: str | None = None

    def __post_init__(self):
        if self.upper is None and self.lower is None:
            raise ValueError("a Constraint needs an 'upper' and/or 'lower' bound.")


@dataclass
class OptimizeResult:
    """Result of :func:`optimize_design`.

    Attributes
    ----------
    input_names : list[str]
        Names of the design variables (order of ``x``).
    x : np.ndarray
        The optimal design vector.
    objective : float
        Objective value at ``x`` (in the original sense -- already un-negated for
        a ``maximize`` run).
    constraint_values : dict
        ``name -> fn(x)`` for every constraint at the optimum.
    feasible : bool
        Whether every constraint is satisfied at ``x`` (within ``constraint_tol`` of its limit).
    success : bool
        The optimizer reported convergence for the chosen start.
    message : str
        Optimizer status message.
    n_iter, n_starts : int
        Iterations of the winning run; number of multistart runs.
    """

    input_names: list[str]
    x: np.ndarray
    objective: float
    constraint_values: dict
    feasible: bool
    success: bool
    message: str
    n_iter: int
    n_starts: int

    @property
    def x_named(self) -> dict:
        """The optimal design as a ``name -> value`` dict."""
        return {n: float(v) for n, v in zip(self.input_names, self.x, strict=True)}

    def report(self) -> str:
        lines = [
            f"optimize_design: objective = {self.objective:.6g} "
            f"({'feasible' if self.feasible else 'INFEASIBLE'}, "
            f"{'converged' if self.success else 'not converged'})"
        ]
        for n, v in self.x_named.items():
            lines.append(f"  {n} = {v:.6g}")
        for n, v in self.constraint_values.items():
            lines.append(f"  [{n}] = {v:.6g}")
        return "\n".join(lines)


class _Scaled:
    """A scalar JAX function of the design, over the unit box: ``value(u)`` and
    ``grad(u)`` at ``x = low + width * u``, as numpy."""

    def __init__(self, fn, low, width):
        def of_unit(u):
            return jnp.asarray(fn(low + width * u), dtype=float).reshape(())

        self._value_and_grad = jax.jit(jax.value_and_grad(of_unit))

    def value(self, u) -> float:
        return float(self._value_and_grad(jnp.asarray(u, dtype=float))[0])

    def grad(self, u) -> np.ndarray:
        return np.asarray(self._value_and_grad(jnp.asarray(u, dtype=float))[1], dtype=float)

    def variation(self, starts) -> float:
        """How much the function changes across the box, from its slopes at the
        starting points: its size as the optimizer sees it, which an added
        constant does not change. Where every start is a stationary point it is
        the largest magnitude of the value there, and 1 where that is 0 too."""
        slope = max(float(np.max(np.abs(self.grad(u)))) for u in starts)
        value = max(abs(self.value(u)) for u in starts)
        return next((s for s in (slope, value) if np.isfinite(s) and s > 0.0), 1.0)


@dataclass
class _Limit:
    """One side of a :class:`Constraint`, ``side * (fn(x) - limit) <= 0``, and
    the size it is judged by: the limit's own, or, for a limit of 0, the
    function's variation across the box."""

    fn: _Scaled
    limit: float
    side: float
    size: float

    def as_scipy(self) -> dict:
        """The limit as SciPy takes it, ``g(u) >= 0``, relative to its size."""
        k = -self.side / self.size
        return {
            "type": "ineq",
            "fun": lambda u: k * (self.fn.value(u) - self.limit),
            "jac": lambda u: k * self.fn.grad(u),
        }

    def met(self, value: float, slack: float) -> bool:
        return self.side * (value - self.limit) <= slack * self.size


def _limits(constraints, functions, starts) -> list[list[_Limit]]:
    """Each constraint's limits, its ``upper`` and ``lower`` as given."""
    return [
        [
            _Limit(fn, limit, side, abs(limit) or fn.variation(starts))
            for limit, side in ((c.upper, 1.0), (c.lower, -1.0))
            if limit is not None
        ]
        for c, fn in zip(constraints, functions, strict=True)
    ]


def _starting_points(low, width, x0, n_starts: int, seed: int) -> np.ndarray:
    """The starts in the unit box, ``(n, d)``: quasi-random ones for a
    multistart, else ``x0`` or the box centre."""
    d = len(low)
    if n_starts > 1:
        return _unit_sample(d, n_starts, "sobol", seed)[0][:n_starts]
    if x0 is None:
        return np.full((1, d), 0.5)
    return (np.asarray(x0, dtype=float).reshape(1, d) - low) / width


def optimize_design(
    objective: Callable,
    bounds: Sequence,
    *,
    input_names: Sequence[str] | None = None,
    constraints: Sequence[Constraint] = (),
    x0: Sequence[float] | None = None,
    maximize: bool = False,
    method: str = "SLSQP",
    n_starts: int = 1,
    seed: int = 0,
    tol: float = 1e-6,
    constraint_tol: float = 1e-4,
) -> OptimizeResult:
    """Minimise (or maximise) an objective over a bounded design space subject to
    inequality constraints, using autodiff gradients.

    The canonical use is "size a design to a permit at minimum cost": ``objective``
    is an operational-cost / energy metric and each :class:`Constraint` is an
    effluent-quality ceiling. ``objective`` and the constraint functions share the
    ``fn(x) -> scalar`` contract of :func:`monte_carlo` -- they build the params /
    initial state and run the solve themselves -- and must be JAX-differentiable,
    since their gradients are taken by autodiff and passed to the optimizer (a
    gradient-based, constrained NLP solver via SciPy).

    Parameters
    ----------
    objective : callable
        ``objective(x) -> scalar`` to minimise (or maximise; see ``maximize``).
    bounds : sequence of (low, high)
        Box bounds for each design variable, length ``d``.
    input_names : sequence of str, optional
        Design-variable names (defaults to ``x0..``).
    constraints : sequence of Constraint
        Inequality constraints ``lower <= c.fn(x) <= upper``.
    x0 : sequence of float, optional
        Starting point. Defaults to the box centre; with ``n_starts > 1`` it is
        ignored in favour of quasi-random starts.
    maximize : bool
        Maximise instead of minimise.
    method : str
        SciPy constrained method (default ``"SLSQP"``; ``"trust-constr"`` also
        works with bounds + constraints).
    n_starts : int
        Multistart count -- quasi-random (Sobol) starts in the box; the best
        feasible optimum is returned. Escapes local minima on multimodal designs.
    seed : int
        Seed for the multistart sampler (reproducible).
    tol : float
        Optimizer tolerance, relative to how much the objective changes across
        the box (from its slopes at the start), so it does not depend on the
        units of the objective, the limits or the design variables.
    constraint_tol : float
        The slack within which a constraint counts as satisfied when judging
        feasibility / picking the multistart winner, relative to the limit
        itself: 1e-4 accepts 0.01 % over. For a limit of 0 it is relative to how
        much the constraint changes across the box.

    Returns
    -------
    OptimizeResult
    """
    from scipy.optimize import minimize

    low, high = np.asarray([(float(lo), float(hi)) for lo, hi in bounds]).T
    d = len(low)
    if input_names is None:
        input_names = [f"x{j}" for j in range(d)]
    elif len(input_names) != d:
        raise ValueError(f"input_names has {len(input_names)} entries but bounds has d={d}.")
    input_names = list(input_names)
    sign = -1.0 if maximize else 1.0

    # The search runs over the unit box on an objective and limits divided by
    # their sizes, so tol means the same whatever units the design is stated in.
    width = np.where(high > low, high - low, 1.0)
    starts = _starting_points(low, width, x0, n_starts, seed)
    goal = _Scaled(objective, low, width)
    size = sign * goal.variation(starts)
    functions = [_Scaled(c.fn, low, width) for c in constraints]
    limits = _limits(constraints, functions, starts)

    def _feasible(values):
        return all(
            limit.met(v, constraint_tol)
            for v, ls in zip(values, limits, strict=True)
            for limit in ls
        )

    best = None
    for start in starts:
        res = minimize(
            lambda u: goal.value(u) / size,
            start,
            jac=lambda u: goal.grad(u) / size,
            bounds=[(0.0, float(h > lo)) for lo, h in zip(low, high, strict=True)],
            constraints=[limit.as_scipy() for ls in limits for limit in ls],
            method=method,
            tol=tol,
        )
        values = [fn.value(res.x) for fn in functions]
        feasible = _feasible(values)
        # Prefer a feasible point; among equally feasible, a converged optimizer
        # result over a non-converged one (don't let a failed solve with a lower
        # objective win); then the lower objective.
        key = (not feasible, not bool(res.success), float(res.fun))
        if best is None or key < best[0]:
            best = (key, res, feasible, values)

    assert best is not None, "there is always at least one start"
    _, res, feasible, values = best
    return OptimizeResult(
        input_names=input_names,
        x=np.clip(low + width * np.asarray(res.x, dtype=float), low, high),
        objective=goal.value(res.x),
        constraint_values={
            c.name or f"c{i}": v for i, (c, v) in enumerate(zip(constraints, values, strict=True))
        },
        feasible=feasible,
        success=bool(res.success),
        message=str(res.message),
        n_iter=int(getattr(res, "nit", 0)),
        n_starts=len(starts),
    )
