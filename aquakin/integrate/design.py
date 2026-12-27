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
    """A scalar JAX function of the scaled design: ``value(u)`` and ``grad(u)`` at
    ``x = origin + width * u``, as numpy."""

    def __init__(self, fn, origin, width):
        def of_unit(u):
            return jnp.asarray(fn(origin + width * u), dtype=float).reshape(())

        self._value_and_grad = jax.jit(jax.value_and_grad(of_unit))
        self._last: tuple | None = None

    def _at(self, u) -> tuple:
        """The value and gradient at ``u``. The last point is kept: an optimizer
        asks for its value and its gradient apart, and each costs a solve."""
        u = np.array(u, dtype=float)
        if self._last is None or not np.array_equal(self._last[0], u):
            value, grad = self._value_and_grad(jnp.asarray(u))
            self._last = u, float(value), np.asarray(grad, dtype=float)
        return self._last[1:]

    def value(self, u) -> float:
        return self._at(u)[0]

    def grad(self, u) -> np.ndarray:
        return self._at(u)[1]

    def variation(self, u) -> float:
        """How much the function changes across the box at its slope at ``u``: its
        size as an optimizer near there sees it, which an added constant does not
        change. At a stationary point it is the magnitude of the value, and 1
        where that is 0 too."""
        sizes = (float(np.max(np.abs(self.grad(u)))), abs(self.value(u)))
        return next((s for s in sizes if np.isfinite(s) and s > 0.0), 1.0)


@dataclass
class _Limit:
    """One side of a :class:`Constraint`, ``side * (fn(x) - limit) <= 0``."""

    fn: _Scaled
    limit: float
    side: float

    def size(self, u) -> float:
        """What a violation is relative to: the limit's own size, or, for a limit
        of 0, how much the function changes across the box as seen from ``u``."""
        return abs(self.limit) or self.fn.variation(u)

    def as_scipy(self, start) -> dict:
        """The limit as SciPy takes it, ``g(u) >= 0``, relative to its size at
        the start of the search."""
        k = -self.side / self.size(start)
        return {
            "type": "ineq",
            "fun": lambda u: k * (self.fn.value(u) - self.limit),
            "jac": lambda u: k * self.fn.grad(u),
        }

    def met(self, u, slack: float) -> bool:
        """Whether the limit holds at ``u``, within ``slack`` of its size."""
        return self.side * (self.fn.value(u) - self.limit) <= slack * self.size(u)


def _limits(constraints, functions) -> list[_Limit]:
    """Every limit of the constraints, their ``upper`` and ``lower`` as given."""
    return [
        _Limit(fn, limit, side)
        for c, fn in zip(constraints, functions, strict=True)
        for limit, side in ((c.upper, 1.0), (c.lower, -1.0))
        if limit is not None
    ]


#: A box this many times wider than the starting value stands for "no bound".
_OPEN = 1e9


def _widths(low, high, x0) -> np.ndarray:
    """What each design variable is divided by for the search: the width of its
    bounds, or the starting value's magnitude (1 for a start of 0) where they are
    infinite or so wide that they are as good as that."""
    start = np.zeros(len(low)) if x0 is None else np.abs(np.asarray(x0, dtype=float).reshape(-1))
    width = np.where(high > low, high - low, 1.0)
    is_open = ~np.isfinite(width) | ((start > 0.0) & (width > _OPEN * start))
    return np.where(is_open, np.where(start > 0.0, start, 1.0), width)


#: Most times :func:`_search` starts again from where it ended.
_MAX_RESTARTS = 50


def _starting_points(low, high, x0, n_starts: int, seed: int) -> np.ndarray:
    """The starts, ``(n, d)``: quasi-random ones for a multistart, else ``x0`` or
    the box centre."""
    d = len(low)
    if n_starts > 1:
        return low + (high - low) * _unit_sample(d, n_starts, "sobol", seed)[0][:n_starts]
    if x0 is None:
        return 0.5 * (low + high)[None, :]
    return np.asarray(x0, dtype=float).reshape(1, d)


def _search(goal, sign, limits, start, slack, **scipy_args):
    """Minimize ``sign * goal`` under ``limits`` from ``start``, to a tolerance that
    is relative to the size of the objective where the search ends.

    The tolerance is relative to how much the objective changes across the box,
    which is known only from its slope somewhere. A start on a steep part, such as
    an exponential wall, makes it far too loose for the flat part the optimum lies
    in. So the search is started again where it ended, with the size there, until
    it gains no more than the tolerance at that size.

    Returns
    -------
    (res, met) : tuple
        SciPy's result, ``res.fun`` being ``sign * goal`` itself, and whether every
        limit is met there within ``slack``.
    """
    from scipy.optimize import minimize

    def _once(start):
        size = goal.variation(start)
        res = minimize(
            lambda u: sign * goal.value(u) / size,
            start,
            jac=lambda u: sign * goal.grad(u) / size,
            constraints=[limit.as_scipy(start) for limit in limits],
            **scipy_args,
        )
        res.fun = sign * goal.value(res.x)
        return res, all(limit.met(res.x, slack) for limit in limits)

    res, met = _once(start)
    iterations = int(getattr(res, "nit", 0))
    for _ in range(_MAX_RESTARTS):
        again, again_met = _once(res.x)
        iterations += int(getattr(again, "nit", 0))
        if not _rank(again, again_met) < _rank(res, met):
            if not met and not again.success:
                res = again  # at the size here, it cannot meet the limits
            break
        gain = res.fun - again.fun
        res, met, met_before = again, again_met, met
        if met == met_before and gain <= scipy_args["tol"] * goal.variation(res.x):
            break
    else:
        res.success = False
        res.message = f"Still improving after {_MAX_RESTARTS} restarts from where the search ended"
    res.nit = iterations
    return res, met


def _rank(res, met: bool) -> tuple[bool, bool, float]:
    """What the results of searches are compared by, the lowest first: a feasible
    point, then a converged result over one that is not (so that a failed solve
    with a lower objective does not win), then the lower objective."""
    return not met, not bool(res.success), float(res.fun)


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
        the box at its slope where the search ends, so it does not depend on the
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
    low, high = np.asarray([(float(lo), float(hi)) for lo, hi in bounds]).T
    d = len(low)
    if input_names is None:
        input_names = [f"x{j}" for j in range(d)]
    elif len(input_names) != d:
        raise ValueError(f"input_names has {len(input_names)} entries but bounds has d={d}.")
    input_names = list(input_names)
    sign = -1.0 if maximize else 1.0

    # The search runs over the box scaled to about 1, on an objective and limits
    # divided by their sizes, so tol means the same whatever units the design is
    # stated in.
    starts = _starting_points(low, high, x0, n_starts, seed)
    width = _widths(low, high, None if n_starts > 1 else x0)
    origin = np.where(np.isfinite(low), low, 0.0)
    goal = _Scaled(objective, origin, width)
    functions = [_Scaled(c.fn, origin, width) for c in constraints]
    limits = _limits(constraints, functions)
    box = list(zip((low - origin) / width, (high - origin) / width, strict=True))

    best = None
    for start in (starts - origin) / width:
        res, feasible = _search(
            goal, sign, limits, start, constraint_tol, bounds=box, method=method, tol=tol
        )
        if best is None or _rank(res, feasible) < _rank(*best):
            best = res, feasible

    assert best is not None, "there is always at least one start"
    res, feasible = best
    values = {
        c.name or f"c{i}": fn.value(res.x)
        for i, (c, fn) in enumerate(zip(constraints, functions, strict=True))
    }
    return OptimizeResult(
        input_names=input_names,
        x=np.clip(origin + width * np.asarray(res.x, dtype=float), low, high),
        objective=goal.value(res.x),
        constraint_values=values,
        feasible=feasible,
        success=bool(res.success),
        message=str(res.message),
        n_iter=int(getattr(res, "nit", 0)),
        n_starts=len(starts),
    )
