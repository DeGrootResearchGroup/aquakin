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

from aquakin.core.phases import particulate_species
from aquakin.plant.units import SteadyStateAdvisor, unit_model
from aquakin.utils.user_frames import USER_CALL_SKIP

#: States named by a report: those within this factor of the fastest one, relative
#: to their size (two solids that build up together change at the same relative
#: rate, and round-off alone decides which is first) ...
_NAMED_WITHIN = 2.0
#: ... and at most this many of them.
_NAMED_AT_MOST = 3
#: A state is washed out of a refused root when less than this share of its start is left.
_LOST_FRACTION = 1e-6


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
        One or more sentences, such as ``"Still changing, by up to 0.001 of its
        own value per d: tank.film4.XS (at 4.57e+05, rising by 460 per d)."``.
        A state that is not finite is named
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
    sentences = [
        f"Still changing, by up to {relative[order[0]]:.3g} of its own value{per}: {listed}."
    ]
    for i in chosen:
        unit, _, entry = names[i].partition(".")
        advisor = plant.units.get(unit)
        if isinstance(advisor, SteadyStateAdvisor):
            advice = advisor.steady_state_advice(entry, float(rate[i]))
            if advice and advice not in sentences:
                sentences.append(advice)
    return " ".join(sentences)


def _is_population(plant, name: str) -> bool:
    """Whether the plant state ``name`` (``unit.entry``) is a biomass: one of its
    model's declared populations, or any solid of a model that declares none."""
    unit, _, entry = name.partition(".")
    model = unit_model(plant.units[unit]) if unit in plant.units else None
    if model is None:
        return False
    biomass = {p.biomass for p in model.populations} or set(particulate_species(model))
    return entry.rsplit(".", 1)[-1] in biomass


def _refused_root(plant, state, rate, start) -> str:
    """Why a state whose rates are all within the tolerance is not a steady state.

    The algebraic solve refuses such a root when it is unstable (a population
    present at the start is gone, and would grow back), when a state in it grows
    slowly without limit, or when the equations do not determine it (a tank
    nothing flows through). The populations that the
    solve took to nearly nothing and that are growing are named.
    """
    text = (
        "Its rates are zero to the tolerance, but the plant does not settle there: the state "
        "is unstable, still drifts slowly, or is not determined (a tank with no flow through it)."
    )
    state, rate, start = (np.asarray(a, dtype=float) for a in (state, rate, start))
    lost = np.flatnonzero((start > 0) & (state <= _LOST_FRACTION * start) & (rate > 0))
    names = [n for n in map(plant._describe_state_index, lost.tolist()) if _is_population(plant, n)]
    if not names:
        return text
    more = f" and {len(names) - _NAMED_AT_MOST} more" if len(names) > _NAMED_AT_MOST else ""
    return (
        f"{text} Washed out during the solve, though it would grow back: "
        f"{', '.join(names[:_NAMED_AT_MOST])}{more}. Start from more of it (y0)."
    )


def warn_not_converged(
    plant, result, rate, floor, *, solver: str, start=None, tol: float = 0.0
) -> None:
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
    start : jax.typing.ArrayLike, optional
        The state an algebraic solve started from; with ``tol`` its tolerance on
        the scaled residual. A result within it that was still refused is not
        changing, and says why it was refused instead.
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
    elif start is not None and result.method == "ptc" and result.residual <= tol:
        detail = _refused_root(plant, result.state, rate(), start)
        text = f"{solver} did not converge. {detail}"
    else:
        detail = still_changing(plant, result.state, rate(), floor)
        text = f"{solver} did not converge. {detail}"
    warnings.warn(
        SteadyStateWarning(
            f"{text} The result is the last state reached, not a steady state.", detail
        ),
        skip_file_prefixes=USER_CALL_SKIP,
    )


@contextlib.contextmanager
def quiet_steady_state():
    """Run steady-state solves whose convergence the caller reports itself."""
    with warnings.catch_warnings():
        # The caller reads ``converged`` of every result and reports it once.
        warnings.simplefilter("ignore", SteadyStateWarning)
        yield
