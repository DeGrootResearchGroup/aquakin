"""What made a plant solve's step size collapse.

:func:`collapse_diagnoser` builds the ``diagnose`` that a plant solve hands
:func:`~aquakin.integrate._solver.check_solve_result`: at the state the
collapsed step started from, it evaluates each kinetic unit's process rates
where the unit's ``rhs`` evaluates them (:class:`~aquakin.plant.units.ProcessRateUnit`,
fed the inputs and signals the plant's assembly hands it) and names the one
that turns most sharply (:func:`aquakin.integrate.collapse.diagnose_collapse`).
"""

from __future__ import annotations

from aquakin.integrate.collapse import diagnose_collapse, process_sensitivity
from aquakin.plant.balance import unit_terms_at
from aquakin.plant.units import ProcessRateUnit


def _reaction_point(unit, t, state, inputs, signals, params):
    """A unit's :meth:`~aquakin.plant.units.ProcessRateUnit.reaction_point`,
    in :func:`~aquakin.plant.balance.unit_terms_at`'s term signature."""
    return unit.reaction_point(state, inputs, params, signals)


def collapse_diagnoser(plant, params, rtol: float):
    """``diagnose(t, state)`` for a solve of ``plant`` at ``params``.

    Parameters
    ----------
    plant : Plant
        The plant, with its state and parameter layouts built.
    params : jnp.ndarray
        The full plant parameter vector the solve ran at.
    rtol : float
        The solve's relative tolerance.

    Returns
    -------
    callable
        ``diagnose(t, state)`` -> :class:`~aquakin.integrate.collapse.CollapseDiagnosis`
        or ``None``, ``state`` being the flat plant state.
    """

    def diagnose(t, state):
        names = [n for n in plant._unit_order if isinstance(plant.units[n], ProcessRateUnit)]
        points = unit_terms_at(plant, t, state, params, names, _reaction_point)
        return diagnose_collapse(
            [process_sensitivity(name, plant.units[name].model, *points[name]) for name in names],
            rtol,
        )

    return diagnose
