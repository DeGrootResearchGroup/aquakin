"""The solver settings of a plant forward-sensitivity solve.

:class:`PlantSensitivitySettings` groups the tolerances and step settings of
:meth:`Plant.solve_sensitivity <aquakin.plant.plant.Plant.solve_sensitivity>`
into one value, as :class:`~aquakin.SolverSettings` does for a reactor, so a
configuration is built once and passed to every solve.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

# The two per-stage implicit solves of the augmented ``[y; S]`` system (see
# :meth:`Plant.solve_sensitivity`).
CORRECTORS = ("staggered", "simultaneous")


@dataclass(frozen=True)
class PlantSensitivitySettings:
    """Tolerances and step settings of :meth:`Plant.solve_sensitivity`.

    The reactors take the sensitivity's error control as
    :class:`~aquakin.SensitivityConfig` and their integrator as
    :class:`~aquakin.SolverSettings`; the plant's sensitivity solve has its own
    integrators (the two ``corrector`` choices), so its settings are one value
    of their own.

    Parameters
    ----------
    rtol : float
        Relative step tolerance on the state.
    atol : float or array, optional
        Absolute step tolerance on the state; ``None`` (default) uses the
        per-component plant floor.
    sens_rtol : float, optional
        Relative tolerance on the sensitivity ``S``; ``None`` (default) uses
        ``rtol``.
    param_scale : float or array, optional
        The typical size of each ``wrt`` parameter, one value or one per
        parameter, which sets the absolute tolerance of its sensitivity, the
        state's divided by this size. ``None`` (default) uses the parameter's
        magnitude, or 1 in its own unit for a parameter whose value is exactly 0.
        Give it for a parameter that is close to 0 only because it is nearly
        switched off.
    sens_error_control : bool
        Whether the error of ``S`` enters the step controller's error test
        (default). ``False`` chooses the steps on the state's error alone (the
        CVODES ``errconS = false`` option; staggered corrector only): ``S`` is
        still converged in every implicit stage, to ``sens_rtol``, but its
        truncation error is no longer bounded. When the sensitivity forces
        smaller steps than the state, as on a dynamic BSM2 with many
        parameters, this takes about the state solve's steps, with the error of
        ``S`` uncontrolled: suited to a screening run or an otherwise very long
        one.
    factormax : float, optional
        Largest per-step growth factor of the step size. ``None`` (default)
        keeps each corrector's own default (2 for the staggered controller, 10
        for the ``diffrax`` controller).
    dtmax : float, optional
        Maximum step size, in the plant's own time unit whatever ``time_unit``
        the solve is given.
    max_steps : int
        Step budget (accepted plus rejected steps).
    corrector : {"staggered", "simultaneous"}
        The per-stage implicit solve (see :meth:`Plant.solve_sensitivity`).

    Raises
    ------
    ValueError
        If ``corrector`` is not one of the two, or ``sens_error_control=False``
        is given with the simultaneous corrector.

    Examples
    --------
    >>> settings = aquakin.plant.PlantSensitivitySettings(rtol=1e-8, max_steps=50_000)
    >>> settings.corrector
    'staggered'
    """

    rtol: float = 1e-6
    atol: Any = None
    sens_rtol: float | None = None
    param_scale: Any = None
    sens_error_control: bool = True
    factormax: float | None = None
    dtmax: float | None = None
    max_steps: int = 1_000_000
    corrector: str = "staggered"

    def __post_init__(self):
        if self.corrector not in CORRECTORS:
            raise ValueError(f"corrector must be one of {CORRECTORS}; got {self.corrector!r}.")
        if not self.sens_error_control and self.corrector != "staggered":
            raise ValueError(
                "sens_error_control=False is supported by corrector='staggered' only; "
                "the simultaneous corrector's error norm always includes S."
            )

    @classmethod
    def from_keywords(cls, keywords: dict, *, what: str) -> PlantSensitivitySettings:
        """Build the settings from loose keywords, refusing any it does not hold.

        The plant analyses that run :meth:`Plant.solve_sensitivity` for the
        caller (forward-mode :meth:`Plant.dynamic_sensitivity` and
        :meth:`Plant.dynamic_dgsm`, :func:`~aquakin.plant.plant_fisher_information`)
        take its settings as plain keywords; this is where they become one value.

        Parameters
        ----------
        keywords : dict
            Field names of this class and their values.
        what : str
            The caller, named in the error.

        Returns
        -------
        PlantSensitivitySettings

        Raises
        ------
        TypeError
            If ``keywords`` holds a name that is not a field.
        """
        names = [f.name for f in fields(cls)]
        extra = sorted(set(keywords) - set(names))
        if extra:
            raise TypeError(
                f"{what} runs the solve through solve_sensitivity, which does not "
                f"accept {extra}; it accepts {' / '.join(names)}."
            )
        return cls(**keywords)
