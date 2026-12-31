"""The coordinates a fit is searched in: each parameter divided by its size.

SciPy's gradient tests are absolute. L-BFGS-B and least squares stop when no entry of
the gradient, in the loss per unit of the coordinate, is above a tolerance, and their
first step is about one unit long. A parameter without a transform is its own
coordinate, so both depended on its unit: a rate constant near 1e9 passed the test at
any start, which came back as converged, and one near 1e-6 was first stepped a million
times too far. Divided by its size it is of order 1 in any unit. A logarithm, a
log-odds and a fitted pool (a logarithm too) have no unit and are searched as they are.

The scale reaches only SciPy: the objective, the bounds, the result, the posterior and
the profile are in the parameters' own units.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

# A parameter whose own size, as a step, changes the loss by less than this part of it
# may be far below its answer, where its size says nothing of how far it has to go: the
# start is then moved away from zero while that lowers the loss (_grown).
_WEAK = 1e-2

# Each value tried is this many times the one before, and at most this many are: going up
# from a small value, and going down from the first step tried off zero.
_FACTOR = 10.0
_MOST_LARGER = 40
_MOST_SHORTER = 12

# A small parameter is moved only where that lowers the loss by this part of it, so one
# the data hardly see is not moved by the rounding of the solves.
_WORTH_MOVING = 1e-4

# One parameter's move can show the loss another's (the rate constant of a pool whose
# size started near zero), so the parameters are gone over again, at most this often.
_MOST_PASSES = 5


class _Coordinates(NamedTuple):
    """The optimizer's coordinates ``z = theta / scale``, inside the bounds ``lb`` and
    ``ub`` of ``theta``."""

    scale: np.ndarray
    lb: np.ndarray
    ub: np.ndarray

    @classmethod
    def within(cls, scale, lb=None, ub=None) -> _Coordinates:
        """Those of ``scale``, with an open side where a bound is ``None``."""
        return cls(
            scale,
            np.full_like(scale, -np.inf) if lb is None else np.asarray(lb, dtype=float),
            np.full_like(scale, np.inf) if ub is None else np.asarray(ub, dtype=float),
        )

    def scaled(self, theta) -> np.ndarray:
        """``theta`` in the optimizer's coordinates."""
        return np.asarray(theta, dtype=float) / self.scale

    def theta(self, z) -> np.ndarray:
        """The fitted coordinates at ``z``: exactly on a bound where ``z`` is on its
        own, though the division and the product each round."""
        z = np.asarray(z, dtype=float)
        theta = np.clip(z * self.scale, self.lb, self.ub)
        theta = np.where(z <= self.scaled(self.lb), self.lb, theta)
        return np.where(z >= self.scaled(self.ub), self.ub, theta)

    def bound_pairs(self) -> list[tuple[float | None, float | None]] | None:
        """The bounds of ``z`` as L-BFGS-B takes them; ``None`` with no bound at all."""
        if not (np.isfinite(self.lb).any() or np.isfinite(self.ub).any()):
            return None
        return [
            (lo if np.isfinite(lo) else None, hi if np.isfinite(hi) else None)
            for lo, hi in zip(
                self.scaled(self.lb).tolist(), self.scaled(self.ub).tolist(), strict=True
            )
        ]


class _Start(NamedTuple):
    """Where a run starts and what its coordinates are divided by (:func:`_place_start`)."""

    #: The start, shape ``(n_theta,)``.
    x: np.ndarray
    #: The scale of each coordinate, shape ``(n_theta,)``, positive.
    scale: np.ndarray
    #: Whether some untransformed parameter hardly changes the loss at ``x``.
    weak: bool


def _place_start(untransformed, x_start, evaluate, lb=None, ub=None) -> _Start:
    """Where the optimizer starts, and the scale of its coordinates there.

    Parameters
    ----------
    untransformed : np.ndarray or None
        Which coordinates are a parameter's own value, shape ``(n_theta,)``; ``None``:
        none is, and nothing is evaluated.
    x_start : np.ndarray
        The start given, shape ``(n_theta,)``, inside the bounds.
    evaluate : callable
        ``evaluate(x) -> (loss, gradient)`` of what the optimizer minimizes; an infinite
        loss where that cannot be had.
    lb, ub : np.ndarray, optional
        The bounds, shape ``(n_theta,)``, infinite where open.

    Returns
    -------
    _Start
        Its ``x`` is the start given, except for an untransformed parameter at zero, or
        so small that a step of its size hardly changes the loss. That one is moved away
        from zero as far as the loss falls, in tenfold steps. Its ``scale`` is the
        magnitude of an untransformed parameter at ``x``, and 1 for every other
        coordinate; for a parameter left at zero, the distance between its bounds, or 1
        where they are open.

    Notes
    -----
    Everything here carries a parameter's unit once, or not at all, so the optimizer
    takes the same steps in any unit. A start at its optimum costs one evaluation and
    at most one for each parameter.
    """
    x = np.array(x_start, dtype=float)
    scale = np.ones_like(x)
    if untransformed is None or not np.any(untransformed):
        return _Start(x, scale, False)
    lb = np.full_like(x, -np.inf) if lb is None else np.asarray(lb, dtype=float)
    ub = np.full_like(x, np.inf) if ub is None else np.asarray(ub, dtype=float)
    own = np.flatnonzero(untransformed)
    weak = False
    for _ in range(_MOST_PASSES):
        loss, gradient = evaluate(x)
        if not (np.isfinite(loss) and np.all(np.isfinite(gradient))):
            break
        weak = bool(np.any(np.abs(gradient[own] * x[own]) < _WEAK * max(abs(loss), 1.0)))
        before = x.copy()
        for i in own:
            loss = _move_one(evaluate, x, i, float(loss), float(gradient[i]), (lb[i], ub[i]))
        if np.array_equal(x, before):
            break
    size = np.abs(x[own])
    width = ub[own] - lb[own]
    at_zero = np.where((width > 0.0) & np.isfinite(width), width, 1.0)
    scale[own] = np.where(size > 0.0, size, at_zero)
    return _Start(x, scale, weak)


def _outgrown(untransformed, x, scale) -> bool:
    """Whether a run that ended at ``x`` took an untransformed parameter to more than ten
    times its ``scale`` or less than a tenth of it, so that the scale no longer fits it."""
    if untransformed is None:
        return False
    size = np.abs(np.asarray(x, dtype=float))[untransformed] / scale[untransformed]
    return bool(np.any((size > _FACTOR) | ((size < 1.0 / _FACTOR) & (size > 0.0))))


# How far from a start that is asked whether it is a minimum (in its scaled coordinates;
# the farther only where the loss is flat at the nearer), and the parts of the loss that
# count as lower there, and as a change at all.
_PROBES = (0.01, 0.1)
_LOWER = 1e-6
_CHANGED = 1e-9


def _is_minimum(evaluate, x, scale, lb=None, ub=None) -> bool:
    """Whether the loss at ``x`` is lowest along each coordinate, and depends on one.

    What a search that gained nothing is asked: SciPy's tests also stop on a flat part
    of the loss far from the answer, where a rate constant is so large that everything
    it consumes is gone at every sample.

    Parameters
    ----------
    evaluate, x, lb, ub
        As :func:`_place_start` takes them.
    scale : np.ndarray
        The scale of each coordinate, shape ``(n_theta,)``.

    Returns
    -------
    bool
        ``False`` when the loss is lower 1 % of ``scale`` either side of ``x`` along some
        coordinate, or the same up to 10 % along every one. A side is looked at no
        farther than its bound, and bounds that leave no coordinate room for a step
        leave no lower loss either.
    """
    x = np.asarray(x, dtype=float)
    loss = float(evaluate(x)[0])
    level = max(abs(loss), 1.0)
    for probe in _PROBES:
        rises, room = False, False
        for i in range(x.size):
            lo = -np.inf if lb is None else lb[i]
            hi = np.inf if ub is None else ub[i]
            for step in (-probe * scale[i], probe * scale[i]):
                value = float(np.clip(x[i] + step, lo, hi))
                room = room or value == x[i] + step
                if value == x[i]:
                    continue
                tried = _loss_with(evaluate, x, i, value)
                if tried < loss - _LOWER * level:
                    return False
                rises = rises or tried > loss + _CHANGED * level
        if rises or not room:
            return True
    return False


def _move_one(evaluate, x, i, loss, slope, bounds) -> float:
    """Move ``x[i]`` (in place) away from zero where it is at zero, or too small to be
    its own scale, and that lowers the loss; returns the loss at ``x``."""
    level = max(abs(loss), 1.0)
    downhill = -np.sign(slope)
    room = (bounds[1] - x[i]) if downhill > 0 else (x[i] - bounds[0])
    if slope == 0.0 or room <= 0.0 or downhill * x[i] < 0.0 or abs(slope * x[i]) >= _WEAK * level:
        return loss
    if x[i] == 0.0:
        # The step at which the gradient would take the loss to zero, and shorter ones.
        steps = min(level / abs(slope), room) / _FACTOR ** np.arange(_MOST_SHORTER)
        return _first_lower(evaluate, x, i, loss, downhill * steps)
    return _grown(evaluate, x, i, loss, bounds)


def _first_lower(evaluate, x, i, loss, values) -> float:
    """Set ``x[i]`` to the first of ``values`` with a lower loss, if any."""
    for value in values:
        tried = _loss_with(evaluate, x, i, value)
        if tried < loss:
            x[i] = value
            return tried
    return loss


def _grown(evaluate, x, i, loss, bounds) -> float:
    """Multiply ``x[i]`` by ten while that lowers the loss, up to its bound; undone where
    it all came to too little (``_WORTH_MOVING``)."""
    given = x[i], loss
    for _ in range(_MOST_LARGER):
        larger = float(np.clip(_FACTOR * x[i], *bounds))
        if larger == x[i]:
            break
        tried = _loss_with(evaluate, x, i, larger)
        if not tried < loss:
            break
        x[i], loss = larger, tried
    if given[1] - loss < _WORTH_MOVING * max(abs(given[1]), 1.0):
        x[i], loss = given
    return loss


def _loss_with(evaluate, x, i, value) -> float:
    """The loss at ``x`` with ``x[i]`` set to ``value``."""
    trial = x.copy()
    trial[i] = value
    return float(evaluate(trial)[0])


# A run is continued at a new scale at most this often.
_MOST_CONTINUED = 3

# A search that lowers the loss by no more than this part of it has gained nothing.
_NO_GAIN = 1e-6

#: What a fit that gained nothing says, unless it is at a minimum.
STAYED = "the search did not lower the loss, and did not start at a minimum of it"


def searched(run, evaluate, untransformed, x_start, bounds, attempted, *, judge=True):
    """One search from ``x_start``, each untransformed parameter divided by its size.

    A run that took a parameter to another size altogether is continued from where it
    ended, in coordinates of the new size: at the old one its tests are too loose or too
    strict, and its steps too long. A parameter that hardly changed the loss at the start
    may also have been unable to until the others were fitted. Where one did, the point
    the run ended on is placed again (:func:`_place_start`), and the run continued when
    that moves it. Only a run that finished is continued. What it found is kept where the
    solve fails in the next one, and it has still finished where the next one gains nothing
    and is stopped.

    Parameters
    ----------
    run : callable
        ``run(coordinates, x)``: one optimizer run from ``x`` in the
        :class:`_Coordinates` given, returning a named tuple with ``x`` (not scaled),
        ``fun``, ``success``, ``message``, ``nit`` and ``start_fun``, the loss it
        started from.
    evaluate, untransformed, x_start
        As :func:`_place_start` takes them.
    bounds : tuple
        ``(lb, ub)``, as :func:`_place_start` takes them.
    attempted : callable
        ``attempted(f)``: ``(f(), None)``, or ``(None, error)`` where a forward solve
        fails in it.
    judge : bool
        Whether to ask of a search that gained nothing if it ended at a minimum. A grid
        point of a profile does not: what is left to fit there may do nothing.

    Returns
    -------
    out : named tuple
        The last run's result, with the iterations of all of them. A search that gained
        nothing has succeeded only if it ended at a minimum (:func:`_is_minimum`), as
        one started there does, unless ``judge`` is off.
    scale : np.ndarray
        The scale of the start, shape ``(n_theta,)``.
    """
    lb, ub = bounds
    start = _place_start(untransformed, x_start, evaluate, lb, ub)
    first_scale = start.scale
    out = run(_Coordinates.within(start.scale, lb, ub), start.x)
    least_gain = _NO_GAIN * max(abs(out.start_fun), 1.0)
    enough = out.start_fun - least_gain if np.array_equal(start.x, x_start) else np.inf
    for _ in range(_MOST_CONTINUED):
        grown = _outgrown(untransformed, out.x, start.scale)
        left = not np.array_equal(out.x, start.x)
        if not (out.success and left and (start.weak or grown)):
            break
        start = _place_start(untransformed, out.x, evaluate, lb, ub)
        if not grown and np.array_equal(start.x, out.x):
            break
        coords = _Coordinates.within(start.scale, lb, ub)
        again, _error = attempted(lambda c=coords, x=start.x: run(c, x))
        if again is None:
            break
        again = again._replace(nit=out.nit + again.nit)
        if not again.success and not again.fun < out.fun - _NO_GAIN * max(abs(out.fun), 1.0):
            # What the finished run found stands: its line search found nothing lower.
            out = again._replace(success=out.success, message=out.message)
            break
        out = again
    gained = out.fun < enough
    asked = judge and out.success and not gained
    if asked and not _is_minimum(evaluate, out.x, start.scale, lb, ub):
        out = out._replace(success=False, message=STAYED)
    return out, first_scale
