"""A flowsheet study's integrator settings, and the solve arguments they become.

A study of the flowsheet may give an ``integrator:`` block: the tolerances and
the step settings of every time integration it runs (a dynamic simulation, the
solves of a fit or a profile, a Fisher information's sensitivity). Each setting
left out keeps the plant's default. A study of a batch reactor gives its own in
its ``reactor:`` block instead (:mod:`aquakin.study.reactor`).

What a setting becomes depends on the analysis:

- ``simulate`` and ``scenarios`` in time, and the fitted run a ``calibrate``
  study saves: the :class:`~aquakin.IntegratorConfig` of
  :meth:`~aquakin.plant.Plant.solve`, tolerances included.
- ``calibrate`` and ``profile``: the :class:`~aquakin.IntegratorConfig` of
  every solve of the fit, and ``adjoint_max_steps`` for the discrete adjoint
  (:class:`~aquakin.DifferentiationConfig`). The adjoint controls its own
  steps, so these take no ``dtmax``.
- ``fisher`` and ``rank`` with ``sensitivity: forward``: the settings of
  :meth:`~aquakin.plant.Plant.solve_sensitivity`
  (:class:`~aquakin.plant.PlantSensitivitySettings`), which takes the
  tolerances, ``factormax``, ``dtmax`` and ``max_steps``; with ``sensitivity:
  reverse``, those of the fit.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, field_validator

from aquakin.study.common import _STRICT, StudyError, _to_float

#: The kinds of study that take an ``integrator:`` block.
KINDS = ("simulate", "scenarios", "fisher", "calibrate", "profile", "rank")

#: The settings of :class:`~aquakin.IntegratorConfig` a study may give.
_STEP_SETTINGS = (
    "order",
    "factormax",
    "dtmax",
    "max_steps",
    "colored_jacobian",
    "reuse_jacobian",
)

#: Those that are chosen, not given as a positive number.
_CHOSEN = ("colored_jacobian", "reuse_jacobian")

#: The settings a forward sensitivity solve (``sensitivity: forward``) takes.
_FORWARD_SETTINGS = ("rtol", "atol", "factormax", "dtmax", "max_steps")


def _whole_number(v):
    """A whole float (``1.0e8``, as YAML or a form may give it) where an integer belongs."""
    return int(v) if isinstance(v, float) and v.is_integer() else v


class PlantIntegrator(BaseModel):
    """A flowsheet study's integrator settings; each left out keeps the default.

    ``rtol`` and ``atol`` are the solve's tolerances (``atol`` left out: the
    plant's per-component floor). ``order`` (3 or 5), ``factormax``, ``dtmax``,
    ``max_steps`` and ``colored_jacobian`` (``auto``, ``true`` or ``false``) are
    the fields of :class:`~aquakin.IntegratorConfig`; ``colored_jacobian`` also
    chooses the colouring of the stable discrete adjoint's backward Jacobian.
    ``reuse_jacobian`` (``true`` or ``false``) keeps the Jacobian over several
    steps, with the third-order method.
    ``adjoint_max_steps`` bounds the discrete adjoint's step buffer
    (:class:`~aquakin.DifferentiationConfig`); a reverse-mode gradient's forward
    solve takes no more steps than the smaller of it and ``max_steps``.
    """

    model_config = _STRICT
    rtol: float | None = None
    atol: float | None = None
    order: Literal[3, 5] | None = None
    factormax: float | None = None
    dtmax: float | None = None
    max_steps: int | None = None
    colored_jacobian: Literal["auto"] | bool | None = None
    reuse_jacobian: bool | None = None
    adjoint_max_steps: int | None = None

    _floats = field_validator("rtol", "atol", "factormax", "dtmax", mode="before")(_to_float)
    _ints = field_validator("order", "max_steps", "adjoint_max_steps", mode="before")(_whole_number)

    def given(self) -> dict:
        """The settings the study gives, by name."""
        return self.model_dump(exclude_none=True)


def _settings(names) -> str:
    names = list(names)
    return ", ".join(names[:-1]) + f" and {names[-1]}" if len(names) > 1 else names[0]


def check_integrator(study, where: str) -> None:
    """Refuse an ``integrator:`` block the study cannot use, naming why.

    Parameters
    ----------
    study : aquakin.study.study._Study
        The study's settings.
    where : str
        The study file, for messages.

    Raises
    ------
    StudyError
        If the study is of a batch reactor or of a kind that runs no solve of
        its own, is a steady-state simulation, or gives a setting its analysis
        does not use, or a setting is not positive.
    """
    integrator = study.integrator
    if integrator is None:
        return
    if study.reactor is not None:
        raise StudyError(
            f"{where}: a reactor study gives its integrator settings in its reactor: block"
        )
    if study.kind not in KINDS:
        raise StudyError(f"{where}: {_a(study.kind)} study takes no integrator settings")
    given = integrator.given()
    for name, value in given.items():
        if name not in _CHOSEN and not value > 0:
            raise StudyError(f"{where}: integrator.{name} must be positive; got {value}")
    check_reuse_order(given, f"{where}: integrator")
    if study.kind in ("simulate", "scenarios"):
        if study.time is None:
            raise StudyError(
                f"{where}: integrator settings are for a run in time; give the run's "
                f"time, or leave them out for the steady state"
            )
        if "adjoint_max_steps" in given:
            raise StudyError(
                f"{where}: integrator.adjoint_max_steps bounds a gradient's discrete "
                f"adjoint; {_a(study.kind)} study computes no gradient"
            )
    forward = study.kind in ("fisher", "rank") and study.sensitivity == "forward"
    if "dtmax" in given and not forward and study.kind not in ("simulate", "scenarios"):
        what = (
            f"{_a(study.kind)} study"
            if study.kind in ("calibrate", "profile")
            else "sensitivity: reverse"
        )
        raise StudyError(
            f"{where}: {what} takes no integrator.dtmax: its gradient's solve controls its "
            f"own steps. Leave it out, and lower rtol for a more accurate solve"
        )
    if forward:
        extra = [name for name in given if name not in _FORWARD_SETTINGS]
        if extra:
            raise StudyError(
                f"{where}: a forward sensitivity takes the integrator settings "
                f"{_settings(_FORWARD_SETTINGS)}; {_settings(extra)} "
                f"{'is a setting' if len(extra) == 1 else 'are settings'} of "
                f"sensitivity: reverse"
            )


def check_reuse_order(given: dict, where: str) -> None:
    """Refuse ``reuse_jacobian: true`` with another method than the third-order one.

    Parameters
    ----------
    given : dict
        The integrator settings a study gives, by name.
    where : str
        The block they are in, for messages.

    Raises
    ------
    StudyError
        If the two are given together.
    """
    if given.get("reuse_jacobian") and given.get("order", 3) != 3:
        raise StudyError(
            f"{where}.reuse_jacobian works with the third-order method only; give "
            f"order: 3, or leave reuse_jacobian out"
        )


def _a(word: str) -> str:
    return f"{'an' if word[0] in 'aeiou' else 'a'} {word}"


def _integrator_config(given: dict):
    from aquakin import IntegratorConfig

    names = ("rtol", "atol", *_STEP_SETTINGS)
    return IntegratorConfig(**{n: given[n] for n in names if n in given})


def _diff(given: dict):
    from aquakin import DifferentiationConfig

    if "adjoint_max_steps" not in given:
        return DifferentiationConfig()
    return DifferentiationConfig(adjoint_max_steps=given["adjoint_max_steps"])


def solve_arguments(study) -> dict:
    """The study's keyword arguments of :meth:`~aquakin.plant.Plant.solve`.

    Parameters
    ----------
    study : aquakin.study.study._Study
        The study's settings.

    Returns
    -------
    dict
        ``integrator``, the tolerances in it, and with a ``dtmax`` the ``diff``
        that lets the solve take it; empty without an ``integrator:`` block.
    """
    if study.integrator is None:
        return {}
    given = study.integrator.given()
    arguments: dict = {"integrator": _integrator_config(given)}
    if "dtmax" in given:
        from aquakin import DifferentiationConfig

        # The default gradient takes no cap on the step. This run is not
        # differentiated, so naming the other one changes nothing else.
        arguments["diff"] = DifferentiationConfig(method="through_solve")
    return arguments


def fit_arguments(study) -> dict:
    """The study's keyword arguments of :func:`~aquakin.plant.calibrate_plant`
    (and of a profile's fits): ``integrator``, the tolerances in it, and
    ``diff``."""
    if study.integrator is None:
        return {}
    given = study.integrator.given()
    return {"integrator": _integrator_config(given), "diff": _diff(given)}


def design_arguments(study) -> dict:
    """The study's keyword arguments of
    :func:`~aquakin.plant.plant_fisher_information` and
    :func:`~aquakin.plant.plant_rank_sensor_sets`.

    With ``sensitivity: forward`` the settings are the sensitivity solve's
    (``sensitivity_options``); with ``sensitivity: reverse``, the fit's.
    """
    if study.integrator is None:
        return {}
    given = study.integrator.given()
    if study.sensitivity == "forward":
        return {"sensitivity_options": {n: given[n] for n in _FORWARD_SETTINGS if n in given}}
    return {"integrator": _integrator_config(given), "diff": _diff(given)}
