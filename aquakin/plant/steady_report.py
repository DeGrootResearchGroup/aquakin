"""What a plant's steady-state solve says when it does not converge.

:meth:`Plant.steady_state` and :meth:`Plant.run_to_steady_state` return the last
state they reached with ``converged=False``, and warn through
:func:`warn_not_converged`, which names the states that are still changing. A
caller that runs many solves, or that raises its own error, runs them in
:func:`quiet_steady_state` and reports once.
"""

from __future__ import annotations

import contextlib
import warnings

import numpy as np

from aquakin.plant.units import SteadyStateAdvisor

#: States named by a report: those within this factor of the fastest one, relative
#: to their size (two solids that build up together change at the same relative
#: rate, and round-off alone decides which is first) ...
_NAMED_WITHIN = 2.0
#: ... and at most this many of them.
_NAMED_AT_MOST = 3


class SteadyStateWarning(RuntimeWarning):
    """A plant's steady-state solve returned a state that is not steady.

    ``detail`` is the part of the message after what failed: the states still
    changing, for a caller that says the rest in its own words.
    """

    def __init__(self, message: str, detail: str = ""):
        super().__init__(message)
        self.detail = detail


def still_changing(plant, state, rate, floor) -> str:
    """Name the states changing fastest for their size, with the unit's advice.

    Parameters
    ----------
    plant : Plant
        The plant the state belongs to.
    state, rate : jax.typing.ArrayLike
        The returned state and its rate of change, shape ``(total_state_size,)``.
    floor : jax.typing.ArrayLike
        The floor on ``|state|`` in the relative rate, a scalar or per state.

    Returns
    -------
    str
        One or more sentences, such as ``"Still changing: tank.film4.XS (at
        4.57e+05, rising by 460 per d)."``. A state that is not finite is named
        instead, since it has no rate to compare.
    """
    state, rate = np.asarray(state, dtype=float), np.asarray(rate, dtype=float)
    broken = np.flatnonzero(~(np.isfinite(state) & np.isfinite(rate)))
    if broken.size:
        named = ", ".join(plant._describe_state_index(int(i)) for i in broken[:_NAMED_AT_MOST])
        return f"Not finite, or changing at a rate that is not: {named}."
    relative = np.abs(rate) / np.maximum(np.abs(state), np.asarray(floor, dtype=float))
    order = np.argsort(-relative, kind="stable")[:_NAMED_AT_MOST]
    chosen = [int(i) for i in order if relative[i] * _NAMED_WITHIN >= relative[order[0]]]
    per = f" per {plant.time_unit}" if plant.time_unit else " per unit of time"
    names = {i: plant._describe_state_index(i) for i in chosen}
    listed = ", ".join(
        f"{names[i]} (at {state[i]:.3g}, "
        f"{'rising' if rate[i] > 0 else 'falling'} by {abs(rate[i]):.3g}{per})"
        for i in chosen
    )
    sentences = [f"Still changing: {listed}."]
    for i in chosen:
        unit, _, entry = names[i].partition(".")
        advisor = plant.units.get(unit)
        if isinstance(advisor, SteadyStateAdvisor):
            advice = advisor.steady_state_advice(entry, float(rate[i]))
            if advice and advice not in sentences:
                sentences.append(advice)
    return " ".join(sentences)


def warn_not_converged(plant, result, rate, floor, *, solver: str, stacklevel: int) -> None:
    """Warn (:class:`SteadyStateWarning`) if ``result`` is not a steady state.

    Parameters
    ----------
    plant : Plant
        The plant solved.
    result : SteadyStateResult
        A concrete result; nothing is warned when it converged.
    rate : callable
        Returns the rate of change at ``result.state``; called only to warn.
    floor : jax.typing.ArrayLike
        As for :func:`still_changing`.
    solver : str
        The method, as the warning names it.
    stacklevel : int
        The ``warnings.warn`` stack level, counted from the caller.
    """
    if result.converged:
        return
    if result.method == "past_fold":
        detail = "The branch followed from continuation_from turns back before these parameters."
        text = (
            f"{solver} found no steady state at these parameters on the branch it followed "
            f"from continuation_from: the branch turns back before it reaches them "
            f"(method='past_fold')."
        )
    else:
        detail = still_changing(plant, result.state, rate(), floor)
        text = f"{solver} did not converge. {detail}"
    warnings.warn(
        SteadyStateWarning(
            f"{text} The result is the last state reached, not a steady state.", detail
        ),
        stacklevel=stacklevel + 1,
    )


@contextlib.contextmanager
def quiet_steady_state():
    """Run steady-state solves whose convergence the caller reports itself."""
    with warnings.catch_warnings():
        # The caller reads ``converged`` of every result and reports it once.
        warnings.simplefilter("ignore", SteadyStateWarning)
        yield
