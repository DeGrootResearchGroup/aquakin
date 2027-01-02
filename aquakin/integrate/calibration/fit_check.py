"""Whether the answer of a fit is right, asked apart from the search that found it.

An optimizer reports success when its own test is met. That test reads the gradient it was
given, so a wrong gradient passes it, and so does a place where the loss is flat. Here the
loss is solved again at a few points near the answer and near the start, and no derivative
is taken for granted:

- ``"at a minimum"``: no parameter moved a little lowers the loss;
- ``"gradient"``: the gradient at the start is the slope of the loss there;
- ``"responds"``: the loss depends on something that was fitted;
- ``"misfit"``: with a ``sigma`` given, the data are about as far from the fit as it says.

It costs two solves for each fitted quantity and two more, and two to six more where the
gradient does not agree at once. What the search solved itself is not solved again: its start,
with the gradient there, and its answer.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

from aquakin.integrate.calibration.coords import _joint_names
from aquakin.integrate.calibration.multistart import attempted, least_squares_gradient
from aquakin.integrate.calibration.objective import _add_prior_term
from aquakin.integrate.checks import CheckFinding, CheckReport

if TYPE_CHECKING:
    from aquakin.integrate.calibration.objective import _FitConfig, _ObjectiveBundle
    from aquakin.integrate.calibration.problem import _CalibrationProblem

#: How far a fitted quantity is moved, in parts of its size (of 1 for a logarithm), and how
#: far one that changed nothing is moved then.
MOVE = 0.01
LARGE_MOVE = 0.1

#: The loss is lower when it falls by more than these parts of itself, of the start's, and of
#: that of fitting nothing at all. The last is the error of a solve, squared.
LOWER = 1e-4
LOWER_OF_START = 1e-6
SOLVE_ERROR = 1e-10

#: A log-likelihood tells two fits apart by whole units, so less than this is no gain.
LOWER_LIKELIHOOD = 1e-2

#: A change of the loss by less than this part of it is none.
CHANGED = 1e-9

#: The steps that measure the slope at the start, and how far from it a gradient may be.
SLOPE_STEPS = (1e-3, 1e-4)
SLOPE_TOLERANCE = 0.05

#: A start whose slope is less than this part of its loss is too flat to measure one.
FLAT = 1e-4

#: How many solves are run at once, at most. Each runs on one core, and gives the same bits.
AT_ONCE = 4

#: The misfit per degree of freedom, 1 where the model and ``sigma`` are right, past which
#: a fit is suspect.
MISFIT = 10.0


@dataclass(frozen=True)
class FitCase:
    """A finished fit, as its check needs it. All arrays have shape ``(n,)``.

    Attributes
    ----------
    loss : callable
        ``loss(x) -> float``: what the search minimized, infinite where its solve fails.
    gradient : callable
        ``gradient(x) -> np.ndarray``: the gradient the search was led by.
    start, answer : np.ndarray
        Where the search started and ended, in the coordinates of ``loss``.
    own : np.ndarray of bool
        Which coordinates are a parameter's own value, and so have a size. The others are
        logarithms or log-odds.
    lb, ub : np.ndarray
        The bounds, infinite where open.
    names : list of str
        What each coordinate is, for the messages.
    data_loss : float
        The loss of a model that predicts zero everywhere, which the error of a solve is
        small against.
    likelihood : float or None
        For a loss that is a log-likelihood, the part of it at ``answer`` that is the
        misfit; ``None`` for a mean or a sum of squares.
    misfit : tuple of (float, int) or None
        With a ``sigma`` given, the sum of the squared residuals over it at ``answer``, and
        the observations less the quantities fitted.
    exact : bool
        Whether the noise is estimated and there is none: the loss is then the logarithm of
        the error of the solves, which any move can lower.
    """

    loss: Callable[[np.ndarray], float]
    gradient: Callable[[np.ndarray], np.ndarray]
    start: np.ndarray
    answer: np.ndarray
    own: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    names: list[str]
    data_loss: float
    likelihood: float | None = None
    misfit: tuple[float, int] | None = None
    exact: bool = False

    def sizes(self, x: np.ndarray) -> np.ndarray:
        """What a step of each coordinate at ``x`` is a part of: the magnitude of a
        parameter's own value (the start's where that is zero, or else the distance between
        its bounds), and 1 for a logarithm."""
        width = self.ub - self.lb
        room = np.where(np.isfinite(width) & (width > 0.0), width, 1.0)
        start = np.where(self.start != 0.0, np.abs(self.start), room)
        return np.where(self.own, np.where(x != 0.0, np.abs(x), start), 1.0)


def check_fit(case: FitCase) -> CheckReport:
    """What the check of a finished fit found.

    Parameters
    ----------
    case : FitCase

    Returns
    -------
    CheckReport
        Its findings are ``"at a minimum"``, ``"gradient"``, ``"responds"`` and, with a
        ``sigma`` given, ``"misfit"``.
    """
    # The ends first: a fit's own are still known from its search (``_remembering``).
    answer, start = case.loss(case.answer), case.loss(case.start)
    along = _downhill(case, start)
    ahead = [x for _i, x in _moves(case, MOVE * case.sizes(case.answer))]
    if along is not None:
        ahead += _on_the_way(case, along, SLOPE_STEPS[0])
    case = _solved_at(case, ahead)
    gradient = _gradient(case, start, along)
    findings = [*_at_a_minimum(case, start, answer), gradient]
    if case.misfit is not None:
        findings.append(_misfit(*case.misfit))
    return CheckReport(tuple(findings))


#: What to do about each finding that is against a fit.
_REMEDIES = {
    "gradient": "Fit with another gradient (diff=DifferentiationConfig(...)).",
    "at a minimum": "Start from other values, or from several (OptimizerConfig(n_starts=...)).",
    "responds": "Check that what you observe depends on them.",
    "misfit": "The start, the model or sigma may be wrong: plot the fit against the data, and "
    "start from several values (OptimizerConfig(n_starts=...)).",
}


def _solved_at(case: FitCase, points: Iterable[np.ndarray]) -> FitCase:
    """``case`` with its loss solved at ``points``, several at once."""
    points = list(points)
    with ThreadPoolExecutor(_solves_at_once()) as pool:
        found = list(pool.map(case.loss, points))
    known = {x.tobytes(): loss for x, loss in zip(points, found, strict=True)}

    def loss(x):
        value = known.get(x.tobytes())
        return case.loss(x) if value is None else value

    return replace(case, loss=loss)


def _solves_at_once() -> int:
    """How many solves may run at once: no more than there are cores, and than there is memory
    for if each takes as much as this whole process ever has."""
    most = min(AT_ONCE, os.cpu_count() or 1)
    try:
        import resource  # not on Windows

        with open("/proc/meminfo") as lines:  # Linux alone
            free = next(int(x.split()[1]) for x in lines if x.startswith("MemAvailable"))
    except (ImportError, OSError, StopIteration):
        return min(most, 2)
    return max(1, min(most, 1 + free // resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))


def fit_remedy(report: CheckReport) -> str:
    """What to do about the findings of a report that is not ``"ok"``."""
    against = [f.name for f in report.findings if f.status == report.status]
    return " ".join(remedy for name, remedy in _REMEDIES.items() if name in against)


def failed_message(report: CheckReport) -> str:
    """The ``message`` of a fit whose check failed."""
    return f"failed its check: {report.reasons()}"


def nothing_responds_report(detail: str) -> CheckReport:
    """The report of a fit whose data respond to nothing that was fitted, known without a
    solve: nothing else about it is worth asking."""
    return CheckReport((CheckFinding("responds", "failed", detail),))


def _moves(case: FitCase, steps: np.ndarray):
    """The points one coordinate of the answer is moved to by its entry of ``steps``, up and
    down, no farther than its bounds: ``(i, point)``."""
    for i, step in enumerate(steps):
        for to in (case.answer[i] - step, case.answer[i] + step):
            point = case.answer.copy()
            point[i] = np.clip(to, case.lb[i], case.ub[i])
            if point[i] != case.answer[i]:
                yield i, point


def _at_a_minimum(case: FitCase, start: float, answer: float) -> list[CheckFinding]:
    """Whether a small move of any coordinate lowers the loss, and whether any changes it."""
    least = max(
        LOWER * (abs(answer) if case.likelihood is None else case.likelihood),
        0.0 if case.likelihood is not None else LOWER_OF_START * abs(start),
        SOLVE_ERROR * case.data_loss if case.likelihood is None else LOWER_LIKELIHOOD,
    )
    small = CHANGED * max(abs(answer), abs(start) if np.isfinite(start) else 0.0)
    tried = [(i, x, case.loss(x)) for i, x in _moves(case, MOVE * case.sizes(case.answer))]
    moved = {i for i, _x, loss in tried if abs(loss - answer) > small}
    if tried and not moved:
        # The answer may be so near zero that its own size is no step at all.
        far = LARGE_MOVE * np.maximum(case.sizes(case.answer), case.sizes(case.start))
        tried = [(i, x, case.loss(x)) for i, x in _moves(case, far)]
        moved = {i for i, _x, loss in tried if abs(loss - answer) > small}
    if not tried:
        why = "every fitted quantity is held by its bounds"
        return [CheckFinding(n, "could not tell", why) for n in ("at a minimum", "responds")]
    if not moved:
        # The data may still have led here: a constant so large that what it consumes is gone
        # at every sample can be the best there is. They did not where the start was as good.
        led = start - answer > LOWER_OF_START * max(abs(start), abs(answer))
        still = f"the loss does not change with {', '.join(case.names)}"
        return [
            CheckFinding("at a minimum", "could not tell", "the loss is flat"),
            CheckFinding("responds", "could not tell" if led else "failed", still),
        ]
    i, best, lowest = min(tried, key=lambda move: move[2])
    if case.exact:
        detail = "the fit goes through the data, as near as a solve can tell"
        minimum = CheckFinding("at a minimum", "could not tell", detail)
    elif answer - lowest > least:
        part = (answer - lowest) / max(abs(answer), np.finfo(float).tiny)
        by = f"by {part:.2g} of it" if case.likelihood is None else f"by {answer - lowest:.3g}"
        way = "up" if best[i] > case.answer[i] else "down"
        detail = f"moving {case.names[i]} {way} a little lowers the loss {by}"
        minimum = CheckFinding("at a minimum", "failed", detail)
    else:
        minimum = CheckFinding("at a minimum", "ok", "no small move of a parameter lowers the loss")
    return [minimum, _responds(case, {i for i, *_rest in tried} - moved)]


def _responds(case: FitCase, still: set[int]) -> CheckFinding:
    """What is known of the coordinates in ``still``, whose moves changed nothing."""
    if not still:
        return CheckFinding("responds", "ok", "the loss changes with every fitted quantity")
    names = ", ".join(case.names[i] for i in sorted(still))
    return CheckFinding("responds", "could not tell", f"the loss does not change with {names}")


def _downhill(case: FitCase, start: float) -> np.ndarray | None:
    """One step of every coordinate of the start at once, each downhill as the gradient has
    it, or turned around where it has no room that way (:func:`_with_room`). ``None`` where
    there is no slope to measure: the loss is flat, or was not had.

    So the parts of the gradient add up, and a small one that is wrong, or one that is zero
    and should not be, counts for as much as it can.
    """
    if not np.isfinite(start):
        return None
    sizes = case.sizes(case.start)
    scaled = np.asarray(case.gradient(case.start), dtype=float) * sizes
    if not np.linalg.norm(scaled) > FLAT * max(abs(start), SOLVE_ERROR * case.data_loss):
        return None
    return _with_room(case, np.where(scaled > 0.0, -sizes, sizes) / np.sqrt(scaled.size))


def _gradient(case: FitCase, start: float, along: np.ndarray | None) -> CheckFinding:
    """Whether the gradient at the start is the slope of the loss ``along`` a direction.

    One step that agrees with the gradient is enough, since an error would not. Where it does
    not, a shorter one has to say the same as it. A loss can have a corner at the start (a
    switch, a limit), where the gradient is that of one side: a gradient that is wrong on one
    side is asked about the other.
    """
    name = "gradient"
    if along is None:
        return CheckFinding(name, "could not tell", "there is no slope to measure at the start")
    right = CheckFinding(name, "ok", "the gradient at the start is the slope of the loss")
    gradient = np.asarray(case.gradient(case.start), dtype=float)
    slopes = []
    for way in (along, _with_room(case, -along)):
        claimed = 0.0 if way is None else float(gradient @ way)
        if way is None or abs(claimed) <= FLAT * abs(start):
            return CheckFinding(name, "could not tell", "the loss is too flat at the start")
        measured = _slope(case, start, way, SLOPE_STEPS[0])
        if _agree(claimed, measured):
            return right
        closer = _slope(case, start, way, SLOPE_STEPS[1])
        if not _agree(measured, closer, SLOPE_TOLERANCE * abs(claimed)):
            return CheckFinding(name, "could not tell", "the slope at the start is not smooth")
        if _agree(claimed, closer, abs(measured - closer)):
            return right
        slopes.append((claimed, closer))
    claimed, measured = slopes[0]
    detail = (
        f"the gradient at the start says the loss changes by {claimed:.4g} per unit step, "
        f"and it changes by {measured:.4g}"
    )
    return CheckFinding(name, "failed", detail)


def _with_room(case: FitCase, along: np.ndarray) -> np.ndarray | None:
    """``along``, turned around in each coordinate whose bound is nearer than the slope's
    longest step, and zero in one with room on neither side; ``None`` with none left."""
    reach = 2.0 * max(SLOPE_STEPS) * along

    def inside(step):
        to = case.start + step
        return (to >= case.lb) & (to <= case.ub)

    along = np.where(inside(reach), along, np.where(inside(-reach), -along, 0.0))
    return along if np.any(along) else None


def _slope(case: FitCase, start: float, along: np.ndarray, h: float) -> float:
    """The slope of the loss at the start ``along`` a direction, from two points on that side
    of it, to second order in ``h``."""
    near, far = (case.loss(x) for x in _on_the_way(case, along, h))
    return (-3.0 * start + 4.0 * near - far) / (2.0 * h)


def _on_the_way(case: FitCase, along: np.ndarray, h: float) -> list[np.ndarray]:
    """The two points :func:`_slope` solves at."""
    return [case.start + h * along, case.start + 2.0 * h * along]


def _agree(a: float, b: float, more: float = 0.0) -> bool:
    """Whether two slopes are the same to ``SLOPE_TOLERANCE`` of the larger, and ``more``."""
    return bool(abs(a - b) <= SLOPE_TOLERANCE * max(abs(a), abs(b)) + more)


def _misfit(chi2: float, dof: int) -> CheckFinding:
    """Whether the residuals are about the size ``sigma`` says."""
    name = "misfit"
    if dof <= 0:
        return CheckFinding(name, "could not tell", "as many quantities as data were fitted")
    ratio = chi2 / dof
    if not ratio > MISFIT:
        return CheckFinding(name, "ok", f"{ratio:.2g} times what sigma allows")
    detail = (
        f"the misfit is {ratio:.3g} times what the sigma given allows, "
        f"with {dof} degrees of freedom"
    )
    return CheckFinding(name, "suspect", detail)


# --- The case of a calibration ------------------------------------------


def calibration_case(
    problem: _CalibrationProblem,
    cfg: _FitConfig,
    bundle: _ObjectiveBundle,
    opt_bounds,
    ends,
    n_at_bound: int,
) -> FitCase:
    """The :class:`FitCase` of a fit by :func:`aquakin.calibrate` or :meth:`Plant.calibrate`.

    Parameters
    ----------
    problem, cfg, bundle, opt_bounds
        As the fit had them.
    ends : tuple of array-like
        Its first start and its answer, in the optimizer's coordinates.
    n_at_bound : int
        How many coordinates ended on a bound, which used up no data.

    Returns
    -------
    FitCase
    """
    theta0, theta = (np.asarray(end, dtype=float) for end in ends)

    def gradient(x):
        if cfg.optimizer == "gauss_newton":
            return least_squares_gradient(bundle, jnp.asarray(x))
        return np.asarray(bundle.value_and_grad(jnp.asarray(x))[1])

    known = problem.is_likelihood and not problem.sigma_estimate
    likelihood, misfit, exact = None, None, False
    if known:
        half = _half_misfit(problem, theta, float(bundle.value_and_grad(jnp.asarray(theta))[0]))
        likelihood = half
        misfit = (2.0 * half, problem.n_observations - (theta.size - n_at_bound))
    elif problem.is_likelihood:
        likelihood = 0.5 * problem.n_observations
        exact = _is_exact(problem, bundle, theta)
    own = bundle.untransformed
    data_loss = bundle.data_mean_square
    return FitCase(
        loss=_plain_loss(problem, cfg, bundle),
        gradient=gradient,
        start=theta0,
        answer=theta,
        own=np.zeros(theta.size, dtype=bool) if own is None else own,
        lb=np.asarray(opt_bounds[1], dtype=float),
        ub=np.asarray(opt_bounds[2], dtype=float),
        names=_joint_names(problem),
        data_loss=0.0 if data_loss is None else data_loss / bundle.loss_scale,
        likelihood=likelihood,
        misfit=misfit,
        exact=exact,
    )


def _plain_loss(problem: _CalibrationProblem, cfg: _FitConfig, bundle: _ObjectiveBundle):
    """``loss(x) -> float`` of what the search minimized, less a constant, and infinite where
    the solve fails. It is had from a program the search has compiled: that of the residuals
    or of the noise, which take no gradient, or else that of the loss with its gradient."""

    def solved(x):
        theta = jnp.asarray(x)
        if bundle.sigma_hat_of is not None:
            assert problem.n_obs_per_output is not None, "set for an estimated noise"
            noise = jnp.sum(problem.n_obs_per_output * jnp.log(bundle.sigma_hat_of(theta)))
            return float(noise) + _prior_penalty(problem, theta)
        if cfg.optimizer != "gauss_newton":
            return float(bundle.value_and_grad(theta)[0])
        assert bundle.res_j is not None, "built for the gauss_newton optimizer"
        residual = np.asarray(bundle.res_j(theta), dtype=float)
        return 0.5 * float(residual @ residual)

    def loss(x):
        found, _error = attempted(lambda: solved(x))
        return found if found is not None and np.isfinite(found) else np.inf

    return loss


def _prior_penalty(problem: _CalibrationProblem, theta) -> float:
    """What the priors add to the loss at ``theta``."""
    physical = problem.physical_from_theta(theta[: problem.n_rate])
    pools = theta[problem.n_rate :]
    return float(_add_prior_term(problem, 0.0, physical, pools, problem.ic_center_full))


def _predicting_nothing(problem: _CalibrationProblem):
    """Each dataset's loss and residual, at a prediction of zero everywhere."""
    for times, _span, loss_of, residual_of in problem.dataset_static:
        nothing = jnp.zeros((len(times), problem.n_observed))
        yield np.asarray(loss_of(nothing)), np.asarray(residual_of(nothing))


def _half_misfit(problem: _CalibrationProblem, theta: np.ndarray, loss: float) -> float:
    """Half the sum of the squared residuals over the ``sigma`` given, from the loss at
    ``theta``: what is left of it without its priors and the logarithms of ``sigma``. Those
    are the same whatever the model predicts, so they are had from a prediction of zero."""
    rest = _prior_penalty(problem, jnp.asarray(theta))
    for at_zero, residual in _predicting_nothing(problem):
        rest += float(at_zero) - 0.5 * float(np.sum(residual**2))
    return max(loss - rest, 0.0)


def _is_exact(problem: _CalibrationProblem, bundle: _ObjectiveBundle, theta) -> bool:
    """Whether the noise estimated of some output is no more than the error of a solve."""
    assert bundle.sigma_hat_of is not None, "built for an estimated noise"
    noise = np.asarray(bundle.sigma_hat_of(jnp.asarray(theta))) ** 2
    data = sum(at_zero for at_zero, _residual in _predicting_nothing(problem))
    return bool(np.any(noise * np.asarray(problem.n_obs_per_output) <= SOLVE_ERROR * data))
