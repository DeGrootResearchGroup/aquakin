"""What every part of a study shares: the names of its folder and files, its
kinds and states, :class:`StudyError`, and the time grids of ``study.yaml``.

The file names are part of the stored format: a project written by an earlier
aquakin must still read, so they do not change.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, field_validator

from aquakin.integrate.calibration.saved import COVARIANCE_FILE as COVARIANCE_FILE
from aquakin.integrate.calibration.saved import FIT_FILE as FIT_FILE
from aquakin.integrate.calibration.saved import PARAMETERS_FILE as PARAMETERS_FILE
from aquakin.plant.saved.common import DRAWS_FILE as DRAWS_FILE
from aquakin.plant.saved.common import FINAL_STATE_FILE as FINAL_STATE_FILE
from aquakin.plant.saved.common import INDEX_FILE as INDEX_FILE
from aquakin.plant.saved.common import MEASURED_FILE as MEASURED_FILE
from aquakin.plant.saved.common import STATES_DIR as STATES_DIR
from aquakin.plant.saved.common import STATISTICS_FILE as STATISTICS_FILE
from aquakin.plant.saved.common import STREAM_PREFIX as STREAM_PREFIX
from aquakin.plant.saved.common import STREAMS_FILE as STREAMS_FILE

#: The folder of a project that holds its studies, one folder each.
STUDIES_DIR = "studies"
STUDY_FILE = "study.yaml"
#: The spec file a study follows unless its ``flowsheet:`` names another (and the
#: name of the spec inside a frozen study's snapshot).
SPEC_FILE = "flowsheet.yaml"
RUN_FILE = "run.yaml"
FROZEN_FILE = "frozen.yaml"
RESULTS = "results"
#: Where a run writes; it becomes ``results`` only when the run succeeds.
PARTIAL = "results.partial"
#: A run that failed or was cancelled while earlier results stood: they are kept.
ATTEMPT_FILE = "last_attempt.yaml"
#: Present while a run is in progress, locked by it (:mod:`aquakin.study.running`):
#: when it started and its latest progress.
RUNNING_FILE = "running.yaml"
#: Created to ask the run in progress to stop at its next checkpoint.
CANCEL_FILE = "cancel"
SNAPSHOT = "snapshot"

# Result files, inside ``results/``. Their names are part of the stored format:
# a project written by an earlier aquakin must still read. A calibrate study's
# fit files (PARAMETERS_FILE, FIT_FILE, COVARIANCE_FILE) are those of a saved
# fit, imported above from aquakin.integrate.calibration.saved and re-exported
# here, where the reader and the stored-names test take them. The files any
# folder of saved results holds (final state, streams, measured channels,
# states, index, statistics, draws) are named in aquakin.plant.saved.common.
# simulate at steady state
STREAMS_STEADY_FILE = "streams.yaml"
MEASURED_STEADY_FILE = "measured.yaml"
# fisher
FISHER_FILE = "fisher.csv"
FISHER_SUMMARY_FILE = "summary.yaml"
# calibrate
FITTED_FILE = "fitted.csv"
# profile
PROFILE_FILE = "profile.csv"
PROFILE_SUMMARY_FILE = "profile.yaml"
# rank
RANKING_FILE = "ranking.csv"
# posterior: the summary and diagnostics of its draws (DRAWS_FILE).
POSTERIOR_FILE = "posterior.yaml"
# design: the optimized experiments, the criterion and the standard errors.
DESIGN_FILE = "design.yaml"
#: Inside a frozen posterior study's ``snapshot/``: the frozen copy of its fit.
FIT_SNAPSHOT = "fit"
# evaluate: every figure with its unit, and one row per limit.
EVALUATION_FILE = "evaluation.yaml"
COMPLIANCE_FILE = "compliance.csv"
#: The ``passed`` cell of a limit on a stream that never flowed in the window:
#: neither met nor exceeded (``aquakin_ui/results.py`` reads the same text).
NO_DISCHARGE = "no discharge"
#: Inside a frozen evaluate study's ``snapshot/``: the frozen copy of its simulation.
SIMULATION_SNAPSHOT = "simulation"
# scenarios: each run's overrides, outcome and error, and the figures' units;
# each run's results under SCENARIOS_DIR/<name>/, as a simulate study writes
# them, with its evaluation (EVALUATION_FILE, COMPLIANCE_FILE).
SCENARIOS_FILE = "scenarios.yaml"
SCENARIOS_DIR = "scenarios"
# scenarios: one row per run, its parameters and its evaluation's figures.
COMPARISON_FILE = "comparison.csv"

#: The kinds of study. Each has a runner (``_RUNNERS``), required fields
#: (``_REQUIRED``), a form entry and a result reader (:mod:`aquakin.study.form`).
Kind = Literal[
    "simulate",
    "fisher",
    "calibrate",
    "profile",
    "rank",
    "posterior",
    "design",
    "evaluate",
    "scenarios",
]
KINDS: tuple[str, ...] = get_args(Kind)

_COMMON = ("description", "parameters", "initial_state", "influents")
_FIT = ("free", "observables", "data", "t_span", "sigma", "estimate_sigma")
_FIT_OPTIONS = ("transforms", "use_priors", "n_starts", "max_iter", "time_unit")
#: An evaluation's settings: an evaluate study's, and a scenarios study's for
#: the evaluation of each run.
_EVALUATION = (
    "window",
    "channels",
    "limits",
    "indices",
    "costs",
    "grid_factor",
    "aeration_system",
    "do_saturation",
    "digester_feed_T_C",
    "digester_T_C",
)

#: The fields a kind shows when it studies a batch reactor (``reactor:``) in place
#: of the flowsheet; a kind not listed takes no reactor.
REACTOR_KIND_FIELDS = {
    "fisher": (
        "description",
        "reactor",
        "experiments",
        "observed",
        "parameters",
        "free",
        "t_obs",
        "sigma",
        "time_unit",
        "transforms",
    ),
    "design": (
        "description",
        "reactor",
        "experiments",
        "observed",
        "base_experiments",
        "parameters",
        "free",
        "t_obs",
        "sigma",
        "time_unit",
        "criterion",
        "subset",
        "optimize_times",
        "time_bounds",
        "min_spacing",
        "initial_bounds",
        "transforms",
        "max_iter",
    ),
    "calibrate": (
        "description",
        "reactor",
        "experiments",
        "observed",
        "parameters",
        "free",
        "sigma",
        "estimate_sigma",
        *_FIT_OPTIONS,
        "laplace",
    ),
    "profile": (
        "description",
        "reactor",
        "experiments",
        "observed",
        "parameters",
        "free",
        "sigma",
        "estimate_sigma",
        "profile",
        "grid",
        "delta",
        *_FIT_OPTIONS,
    ),
}


#: What leaving ``use_priors`` out of a study file meant before it defaulted to
#: ``False``: still so for a study run then (``study._unstated_use_priors``).
LEGACY_USE_PRIORS = True


def takes_use_priors(study: Mapping) -> bool:
    """Whether a study's kind fits with the models' priors (``use_priors``).

    Parameters
    ----------
    study : mapping
        The ``study:`` section of a study file, before it is checked: its
        ``kind`` and whether it has a ``reactor``.

    Returns
    -------
    bool
        ``True`` for a calibrate or profile study, of a flowsheet or a reactor.
    """
    tables = KIND_FIELDS if study.get("reactor") is None else REACTOR_KIND_FIELDS
    return "use_priors" in tables.get(str(study.get("kind")), ())


#: The fields each kind shows, and takes, when it studies the flowsheet.
KIND_FIELDS = {
    "simulate": (*_COMMON, "time", "streams", "states", "boundaries", "observables", "integrator"),
    "fisher": (
        *_COMMON,
        "free",
        "observables",
        "t_obs",
        "t_span",
        "sigma",
        "relative_sigma",
        "sigma_floor",
        "sensitivity",
        "time_unit",
        "transforms",
        "integrator",
    ),
    "calibrate": (*_COMMON, *_FIT, *_FIT_OPTIONS, "laplace", "integrator"),
    "profile": (*_COMMON, *_FIT, "profile", "grid", "delta", *_FIT_OPTIONS, "integrator"),
    "posterior": ("description", "fit", "n_chains", "n_draws", "n_warmup", "seed", "prior_space"),
    "rank": (
        *_COMMON,
        "free",
        "candidates",
        "base",
        "t_obs",
        "t_span",
        "criterion",
        "sensitivity",
        "time_unit",
        "transforms",
        "integrator",
    ),
    "evaluate": ("description", "simulation", *_EVALUATION),
    "scenarios": (
        *_COMMON,
        "scenarios",
        "sweep",
        "time",
        "streams",
        "states",
        "boundaries",
        "observables",
        "integrator",
        *_EVALUATION,
    ),
    # A batch reactor's experiments only: no fields of a flowsheet study.
    "design": (),
}

#: Every state :func:`check_study` can report (see :class:`StudyStatus`).
STATES = ("not run", "fresh", "stale", "damaged", "failed", "cancelled")
#: The states of a study whose last run finished, so it has results to show or replace.
RESULT_STATES = ("fresh", "stale", "damaged")


def _now() -> str:
    """The time now, UTC, to the second (ISO 8601), as run records keep it."""
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class StudyError(ValueError):
    """A study that cannot be read, run, frozen or unfrozen as asked."""


_STRICT = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


def _to_float(v):
    return float(v) if isinstance(v, int) and not isinstance(v, bool) else v


class _Grid(BaseModel):
    """Evenly spaced times: ``num`` points from ``start`` to ``stop``."""

    model_config = _STRICT
    start: float
    stop: float
    num: int

    _floats = field_validator("start", "stop", mode="before")(_to_float)


def _times(value) -> list[float]:
    if isinstance(value, _Grid):
        import numpy as np

        return [float(x) for x in np.linspace(value.start, value.stop, value.num)]
    return [float(x) for x in value]
