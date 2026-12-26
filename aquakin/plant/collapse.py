"""What made a plant solve's step size collapse, and what may get it through.

:func:`collapse_diagnoser` builds the ``diagnose`` that a plant solve hands
:func:`~aquakin.integrate._solver.check_solve_result`: at the state the
collapsed step started from, it evaluates each kinetic unit's process rates
where the unit's ``rhs`` evaluates them (:class:`~aquakin.plant.units.ProcessRateUnit`,
fed the inputs and signals the plant's assembly hands it) and names the one
that turns most sharply (:func:`aquakin.integrate.collapse.diagnose_collapse`).

:data:`PLANT_SOLVE_ADVICE`, :data:`FORWARD_FAST_ADVICE` and
:data:`SENSITIVITY_ADVICE` are what the errors of :meth:`Plant.solve`, of its fast
loop and of :meth:`Plant.solve_sensitivity` advise. The last two take no
``persistent_newton``, so the default advice names a setting they refuse.
"""

from __future__ import annotations

from aquakin.integrate._config import PERSISTENT_NEWTON_PLANT_INTEGRATOR
from aquakin.integrate.collapse import diagnose_collapse, process_sensitivity
from aquakin.integrate.solve_advice import INTEGRATOR_ADVICE, SolveAdvice
from aquakin.plant.balance import reaction_point_term, unit_terms_at
from aquakin.plant.units import ProcessRateUnit

_FAST_LOOP = "try forward_fast=True, which gets past more such points but cannot be differentiated"

#: ``Plant.solve``'s default path, for a call that ``forward_fast=True`` would accept
#: (no ``event``, no ``balance``, concrete values).
PLANT_SOLVE_ADVICE = SolveAdvice(
    sharp_turn=(
        "let each implicit stage keep iterating while it converges (pass "
        f"{PERSISTENT_NEWTON_PLANT_INTEGRATOR}), or {_FAST_LOOP}"
    ),
    collapse=(
        "If the stage root finder is giving up there, pass "
        f"{PERSISTENT_NEWTON_PLANT_INTEGRATOR}, or {_FAST_LOOP}."
    ),
    derivative=INTEGRATOR_ADVICE.derivative,
)

#: ``Plant.solve(forward_fast=True)``, which carries no derivative.
FORWARD_FAST_ADVICE = SolveAdvice(
    sharp_turn=(
        "run the default solve, which can let each implicit stage keep iterating "
        "while it converges: drop forward_fast=True and pass "
        f"{PERSISTENT_NEWTON_PLANT_INTEGRATOR}"
    ),
    collapse=(
        "A looser rtol may get past it, or the default solve with its stages iterated "
        f"further: drop forward_fast=True and pass {PERSISTENT_NEWTON_PLANT_INTEGRATOR}."
    ),
)

_DIFFERENCE = (
    "take a central finite difference of Plant.solve instead (with forward_fast=True, or "
    f"with {PERSISTENT_NEWTON_PLANT_INTEGRATOR})"
)
_DERIVATIVE = (
    "If Plant.solve completes there, the derivative itself jumps faster than the solve "
    f"can follow: {_DIFFERENCE}. See 'Derivatives across a sharp kink' in the "
    "sensitivity analysis guide."
)
_DEFAULT_CORRECTOR = (
    'drop corrector="simultaneous", as the default corrector gets past more of them'
)

#: ``Plant.solve_sensitivity`` by its ``corrector``. The staggered one does not
#: name the other: in 108 one-tank solves of dosed iron the simultaneous corrector
#: completed none that the staggered one did not.
SENSITIVITY_ADVICE = {
    "staggered": SolveAdvice(
        sharp_turn=_DIFFERENCE,
        collapse="A looser rtol may get past it.",
        derivative=_DERIVATIVE,
    ),
    "simultaneous": SolveAdvice(
        sharp_turn=f"{_DEFAULT_CORRECTOR}, or {_DIFFERENCE}",
        collapse=(
            'The default corrector gets past more such points: drop corrector="simultaneous", '
            "unless the sensitivity is differentiated again."
        ),
        derivative=_DERIVATIVE,
    ),
}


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
        points = unit_terms_at(plant, t, state, params, names, reaction_point_term)
        return diagnose_collapse(
            [process_sensitivity(name, plant.units[name].model, *points[name]) for name in names],
            rtol,
        )

    return diagnose
