"""What a failed solve's error advises, for the call that ran it.

A solve that runs out of steps, or whose step size collapses, is reported by
:func:`~aquakin.integrate._solver.check_solve_result`. What gets such a solve
through depends on the call: a reactor and ``Plant.solve`` can let their implicit
stages keep iterating (``persistent_newton``), which the plant's fast loop and
its sensitivity solve do not take. Each caller therefore hands the check a
:class:`SolveAdvice` that names only settings that call accepts;
:data:`INTEGRATOR_ADVICE` is the default.
"""

from __future__ import annotations

from dataclasses import dataclass

from aquakin.integrate._config import (
    PERSISTENT_NEWTON_PLANT_INTEGRATOR,
    PERSISTENT_NEWTON_REACTOR_SETTINGS,
)


@dataclass(frozen=True)
class SolveAdvice:
    """The parts of a failed solve's error that depend on the call.

    Parameters
    ----------
    sharp_turn : str
        The end of the sentence "If the step size collapsed where a rate turns
        sharply, ..." in the step-budget error, without its full stop.
    collapse : str
        Whole sentences on what may get a collapsed step size past the time it
        stopped at. Left out when the named rate cannot be resolved at the
        solve's tolerance.
    derivative : str
        Whole sentences on what to do when the derivative, not the state, is
        what the solve cannot follow. Empty for a solve that carries none.
    """

    sharp_turn: str
    collapse: str
    derivative: str = ""


#: The advice for a solve that takes an :class:`~aquakin.IntegratorConfig`: a
#: reactor's, and ``Plant.solve``'s default path.
INTEGRATOR_ADVICE = SolveAdvice(
    sharp_turn=(
        "let each implicit stage keep iterating while it converges: build a "
        f"reactor with {PERSISTENT_NEWTON_REACTOR_SETTINGS}, or pass "
        f"{PERSISTENT_NEWTON_PLANT_INTEGRATOR} to Plant.solve"
    ),
    collapse=(
        "If the stage root finder is giving up there, "
        f"build a reactor with {PERSISTENT_NEWTON_REACTOR_SETTINGS}, or pass "
        f"{PERSISTENT_NEWTON_PLANT_INTEGRATOR} to Plant.solve."
    ),
    derivative=(
        "If the solve is a sensitivity or a gradient and the plain solve completes, "
        "the derivative itself jumps faster than the solve can follow: take a "
        "central finite difference of solve instead. See 'Derivatives across a "
        "sharp kink' in the sensitivity analysis guide."
    ),
)
