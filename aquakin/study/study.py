"""A study: one analysis of a flowsheet project, saved in the project with its results.

A study lives in ``<project>/studies/<name>/``::

    study.yaml      what to run (written by the user or the editor; never rewritten)
    run.yaml        the record of the last run (written by :func:`run_study`)
    results/        what the run produced, every value keyed by name
    frozen.yaml     present while the study is frozen: what the snapshot holds
    snapshot/       the frozen plant: flowsheet.yaml, models/, data/

A **live** study builds the plant from the project's ``flowsheet.yaml`` and is
stale once what that simulates has changed since the run
(:func:`aquakin.plant.spec.spec_inputs` says which input changed). A **frozen**
study builds it from its snapshot, in which every model is a flattened copy
(shipped models too), so no edit to the project and no new shipped model
changes it. A later aquakin still runs it with its own code, and may refuse an
old snapshot. A change of aquakin version is noted, never counted as stale.

The kinds of study: ``simulate`` (a steady state, or a dynamic run from a
chosen initial state), ``fisher`` (the Fisher information of a sensor design),
``calibrate`` (a fit to observations in a data table), ``profile`` (the profile
likelihood of one parameter) and ``rank`` (sensor sets ranked by the
information they give). Two kinds read another study's results instead of
building a plant of their own: ``posterior`` (samples a calibrate study's fit)
and ``evaluate`` (judges a simulate study's plant: its effluent, energy, sludge
and limits, :mod:`aquakin.study.evaluation`).

A ``calibrate``, ``profile`` or ``fisher`` study can instead study a batch
reactor, given by a ``reactor:`` block in place of the flowsheet
(:mod:`aquakin.study.reactor`): the runners dispatch on the target, and the
results, their staleness and freezing work as for a plant.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ValidationError, field_validator

from aquakin.integrate.calibration.noise import PROFILE_RISE_95
from aquakin.integrate.calibration.problem import default_t_span
from aquakin.integrate.calibration.saved import save_calibration
from aquakin.plant.saved.index import (
    IndexInputs,
    data_units,
    flowsheet_plant,
    measured_units,
    plant_observations,
    plant_units,
)
from aquakin.plant.saved.statistics import write_summaries
from aquakin.plant.saved.writer import (
    channel_names,
    measured_columns,
    named_parameters,
)
from aquakin.study.analysis import (
    _data_sigma,
    _fit_options,
    _flattened,
    _read_observations,
    _sampler,
    _write_fisher_files,
    _write_posterior_files,
    _write_profile_files,
)

# Re-exported: the tests and the worker take them from here.
from aquakin.study.analysis import _fit_sigma as _fit_sigma
from aquakin.study.common import (
    _STRICT,
    ATTEMPT_FILE,
    CANCEL_FILE,
    FIT_SNAPSHOT,
    FITTED_FILE,
    FROZEN_FILE,
    KIND_FIELDS,
    LEGACY_USE_PRIORS,
    PARAMETERS_FILE,
    PARTIAL,
    RANKING_FILE,
    REACTOR_KIND_FIELDS,
    RESULT_STATES,
    RESULTS,
    RUN_FILE,
    RUNNING_FILE,
    SIMULATION_SNAPSHOT,
    SNAPSHOT,
    SPEC_FILE,
    STUDY_FILE,
    Kind,
    StudyError,
    _Grid,
    _now,
    _times,
    _to_float,
    takes_use_priors,
)
from aquakin.study.common import COVARIANCE_FILE as COVARIANCE_FILE
from aquakin.study.common import FINAL_STATE_FILE as FINAL_STATE_FILE
from aquakin.study.common import FISHER_FILE as FISHER_FILE
from aquakin.study.common import FISHER_SUMMARY_FILE as FISHER_SUMMARY_FILE
from aquakin.study.common import FIT_FILE as FIT_FILE
from aquakin.study.common import INDEX_FILE as INDEX_FILE
from aquakin.study.common import KINDS as KINDS
from aquakin.study.common import MEASURED_FILE as MEASURED_FILE
from aquakin.study.common import MEASURED_STEADY_FILE as MEASURED_STEADY_FILE
from aquakin.study.common import PROFILE_FILE as PROFILE_FILE
from aquakin.study.common import PROFILE_SUMMARY_FILE as PROFILE_SUMMARY_FILE
from aquakin.study.common import STATES as STATES
from aquakin.study.common import STATES_DIR as STATES_DIR
from aquakin.study.common import STATISTICS_FILE as STATISTICS_FILE
from aquakin.study.common import STREAMS_FILE as STREAMS_FILE
from aquakin.study.common import STREAMS_STEADY_FILE as STREAMS_STEADY_FILE
from aquakin.study.common import STUDIES_DIR as STUDIES_DIR
from aquakin.study.evaluation import (
    _AerationSystem,
    _Costs,
    _Limit,
    aeration_system_of,
    evaluation_settings,
    limits_of,
    run_evaluation,
)
from aquakin.study.integrator import (
    PlantIntegrator,
    check_integrator,
    design_arguments,
    fit_arguments,
    solve_arguments,
)
from aquakin.study.older_snapshot import explaining_older_snapshot
from aquakin.study.project import project_csv_style
from aquakin.study.reactor import (
    _PLANNED,
    check_reactor_study,
    experiment_names,
    freeze_reactor,
    observed_data,
    reactor_inputs,
    run_reactor_study,
    sample_reactor_fit,
)
from aquakin.study.reactor import REQUIRED as REACTOR_REQUIRED
from aquakin.study.running import RunLock, refuse_while_running, run_state
from aquakin.study.scenarios import (
    INFLUENTS,
    run_scenarios,
    scenario_influents,
    scenario_overrides,
)
from aquakin.study.simulate import (
    _channels,
    _flowsheet,
    _plant_set_up,
    _run_simulate,
    simulate_index_inputs,
    study_plant,
)

# Re-exported: size.py takes them from here.
from aquakin.study.simulate import _saved_units as _saved_units
from aquakin.study.simulate import _stream_of as _stream_of
from aquakin.utils.result_files import (
    csv_style,
    read_named_values,
    write_named_values,
    write_trajectory,
    write_yaml,
)
from aquakin.utils.run_warnings import collect_warnings, warning_text
from aquakin.utils.yaml_text import NotUTF8Error, load_yaml, read_yaml_text

__all__ = [
    "StudyError",
    "StudyStatus",
    "check_study",
    "copy_study",
    "freeze_study",
    "load_study",
    "run_study",
    "unfreeze_study",
]

# ---------------------------------------------------------------------------
# What a study runs (study.yaml)
# ---------------------------------------------------------------------------


class _Measure(BaseModel):
    model_config = _STRICT
    measure: str
    weights: dict[str, float] = {}
    keywords: dict[str, float] = {}
    flow: float = 0.0
    temperature: float = 0.0

    @field_validator("weights", "keywords", mode="before")
    @classmethod
    def _int_weights(cls, v):
        return {k: _to_float(x) for k, x in v.items()} if isinstance(v, dict) else v

    _floats = field_validator("flow", "temperature", mode="before")(_to_float)


class _Observable(BaseModel):
    model_config = _STRICT
    stream: str
    channels: list[str | _Measure] | None = None

    @field_validator("channels")
    @classmethod
    def _readable_measures(cls, v):
        """Refuse an unreadable measure expression as the study is written.

        Only the syntax: the species an expression names are resolved against
        the model of the stream it reads, which needs the flowsheet, so they are
        checked when the study runs.
        """
        from aquakin.plant.measures import is_measure_expression, parse_measure

        for channel in v or []:
            if is_measure_expression(channel):
                parse_measure(channel)
        return v


class _Time(BaseModel):
    model_config = _STRICT
    t_span: tuple[float, float]
    t_eval: _Grid | list[float] | None = None
    time_unit: str | None = None

    @field_validator("t_span", mode="before")
    @classmethod
    def _span(cls, v):
        return tuple(_to_float(x) for x in v) if isinstance(v, (list, tuple)) else v

    @field_validator("t_eval", mode="before")
    @classmethod
    def _eval(cls, v):
        return [_to_float(x) for x in v] if isinstance(v, list) else v


class _Candidate(BaseModel):
    """One sensor set of a ``rank`` study."""

    model_config = _STRICT
    name: str
    observables: list[_Observable]
    sigma: float | list[float]
    relative_sigma: bool = False
    sigma_floor: float = 0.0

    @field_validator("sigma", "sigma_floor", mode="before")
    @classmethod
    def _int_sigma(cls, v):
        return [_to_float(x) for x in v] if isinstance(v, list) else _to_float(v)


def _float_values(v):
    return {k: _to_float(x) for k, x in v.items()} if isinstance(v, dict) else v


class _Integrator(BaseModel):
    """A reactor study's integrator settings; each left out keeps the reactor's own."""

    model_config = _STRICT
    rtol: float | None = None
    atol: float | None = None
    order: Literal[3, 5] | None = None
    dtmax: float | None = None
    max_steps: int | None = None
    reuse_jacobian: bool | None = None

    _floats = field_validator("rtol", "atol", "dtmax", mode="before")(_to_float)


class _Reactor(BaseModel):
    """The batch reactor a reactor study runs: its model (a model file relative
    to the study folder, or a shipped model's name), its conditions by name, and
    its integrator settings."""

    model_config = _STRICT
    model: str
    # A published parameter set to load the model with; the study's
    # ``parameters`` go on top of it.
    parameter_set: str | None = None
    conditions: dict[str, float] = {}
    integrator: _Integrator = _Integrator()

    _conditions = field_validator("conditions", mode="before")(_float_values)


class _Experiment(BaseModel):
    """One batch of a reactor study: its initial concentrations by species, and
    the table of its observations (relative to the study folder) for a fit, or
    its sampling times (``t_obs``, the study's when not given) for a Fisher
    information or a design."""

    model_config = _STRICT
    data: str | None = None
    initial: dict[str, float] = {}
    t_obs: _Grid | list[float] | None = None

    _initial = field_validator("initial", mode="before")(_float_values)

    @field_validator("t_obs", mode="before")
    @classmethod
    def _int_times(cls, v):
        return [_to_float(x) for x in v] if isinstance(v, list) else v


class _Study(BaseModel):
    model_config = _STRICT
    kind: Kind
    description: str | None = None
    # The flowsheet, relative to the study folder (a live study's plant).
    flowsheet: str = f"../../{SPEC_FILE}"
    # In place of the flowsheet: a batch reactor (calibrate, profile, fisher,
    # design), its experiments and the species observed in them.
    reactor: _Reactor | None = None
    experiments: list[_Experiment] = []
    # design: experiments already run, counted in the information, not changed.
    base_experiments: list[_Experiment] = []
    observed: list[str] = []
    # Plant parameters changed from the flowsheet's, "<model>.<param>": value.
    parameters: dict[str, float] = {}
    # Influent units fed from a table of the study's in place of the flowsheet's
    # feed, "<influent unit>": table relative to the study folder.
    influents: dict[str, str] = {}
    # "default" (each unit's own), "steady" (the steady state at the
    # parameters), or a named-state file relative to the study folder.
    initial_state: str = "default"
    # simulate, scenarios: a dynamic run when given, otherwise the steady state.
    time: _Time | None = None
    # A flowsheet study's tolerances and step settings for its time integration
    # (aquakin.study.integrator); a reactor study gives its own in reactor:.
    # Unset, it is left out of the study's fingerprint.
    integrator: PlantIntegrator | None = None
    # scenarios: named sets of overrides of plant parameters, on top of
    # ``parameters``, each with optionally its own influent tables
    # ("influents": {unit: table}, on top of ``influents``); or, in their place,
    # one or two parameters swept over values (a list or an even grid; two run
    # every pair).
    scenarios: dict[str, dict[str, float | dict[str, str]]] = {}
    sweep: dict[str, _Grid | list[float]] = {}
    # simulate: streams saved whole (flow, temperature, every species).
    streams: list[str] = []
    # simulate in time: the units whose state is saved over time ("all",
    # "none" or their names), one file each under results/states/.
    states: Literal["all", "none"] | list[str] = "all"
    # simulate: also save the plant's boundaries, the influents and the
    # streams that leave it, beside the streams named.
    boundaries: bool = True
    # simulate: measured channels saved; fisher: the sensor design.
    observables: list[_Observable] = []
    # fisher
    free: list[str] = []
    t_obs: _Grid | list[float] | None = None
    t_span: tuple[float, float] | None = None
    sigma: float | list[float] | None = None
    relative_sigma: bool = False
    sigma_floor: float = 0.0
    sensitivity: Literal["forward", "reverse"] = "forward"
    time_unit: str | None = None
    # calibrate / profile: the observations, a CSV table relative to the study
    # folder with a "t" column and one "<stream>.<channel>" column per channel.
    data: str | None = None
    # The fit is always the Gaussian likelihood of the data, so it needs each
    # channel's measurement error (``sigma``) or ``estimate_sigma``: least squares
    # ignores the error, which leaves uncertainties, profile intervals and the
    # weight of priors without a scale.
    estimate_sigma: bool = False
    transforms: dict[str, Literal["none", "positive_log", "logit"]] = {}
    use_priors: bool = False
    n_starts: int = 1
    max_iter: int = 500
    laplace: bool = False
    # profile
    profile: str | None = None
    grid: _Grid | list[float] | None = None
    # The rise that bounds the interval; left out, the 95 % one of the fit.
    delta: float | None = None
    # rank
    candidates: list[_Candidate] = []
    base: _Candidate | None = None
    criterion: Literal["D", "A", "E", "modified_E"] = "D"
    # posterior: the calibrate study of the same project whose fit is sampled
    # (by name), and the sampler's settings.
    fit: str | None = None
    n_chains: int = 4
    n_draws: int = 1000
    n_warmup: int = 500
    seed: int = 0
    prior_space: Literal["transformed", "physical"] = "transformed"
    # design (with criterion, transforms and max_iter): what is optimized, and
    # the quantities the criterion scores (all free ones when empty).
    subset: list[str] = []
    optimize_times: bool = True
    time_bounds: tuple[float, float] | None = None
    min_spacing: float = 0.0
    initial_bounds: dict[str, tuple[float, float]] = {}
    # evaluate: the simulate study of the same project whose results are
    # evaluated (by name), the part of them evaluated, the effluent channels
    # averaged (the defaults when empty), the benchmark indices, the limits,
    # and the prices and grid carbon intensity of the cost and the footprint;
    # the blowers' design, the oxygen saturation and the digester's
    # temperatures (EvaluationSettings' defaults when unset).
    simulation: str | None = None
    window: tuple[float, float] | None = None
    channels: list[str] = []
    indices: bool = False
    limits: list[_Limit] = []
    costs: _Costs | None = None
    grid_factor: float | None = None
    aeration_system: _AerationSystem | None = None
    do_saturation: float | None = None
    digester_feed_T_C: float | None = None
    digester_T_C: float | None = None

    _evaluation_numbers = field_validator(
        "grid_factor", "do_saturation", "digester_feed_T_C", "digester_T_C", mode="before"
    )(_to_float)

    @field_validator("window", mode="before")
    @classmethod
    def _int_window(cls, v):
        return tuple(_to_float(x) for x in v) if isinstance(v, (list, tuple)) else v

    @field_validator("grid", mode="before")
    @classmethod
    def _int_grid(cls, v):
        return [_to_float(x) for x in v] if isinstance(v, list) else v

    _delta = field_validator("delta", mode="before")(_to_float)
    _spacing = field_validator("min_spacing", mode="before")(_to_float)

    @field_validator("time_bounds", mode="before")
    @classmethod
    def _int_bounds(cls, v):
        return tuple(_to_float(x) for x in v) if isinstance(v, (list, tuple)) else v

    @field_validator("initial_bounds", mode="before")
    @classmethod
    def _int_initial_bounds(cls, v):
        if not isinstance(v, dict):
            return v
        return {
            k: tuple(_to_float(x) for x in b) if isinstance(b, (list, tuple)) else b
            for k, b in v.items()
        }

    @field_validator("parameters", mode="before")
    @classmethod
    def _int_parameters(cls, v):
        return {k: _to_float(x) for k, x in v.items()} if isinstance(v, dict) else v

    @field_validator("scenarios", mode="before")
    @classmethod
    def _int_scenarios(cls, v):
        if not isinstance(v, dict):
            return v
        for name, o in v.items():
            # Checked before the type is, whose message names neither the
            # scenario nor what the key takes.
            for key, x in o.items() if isinstance(o, dict) else ():
                if key == INFLUENTS and not isinstance(x, dict):
                    raise ValueError(
                        f"scenario {name!r}: influents maps an influent unit to its table"
                    )
                if key != INFLUENTS and isinstance(x, dict):
                    raise ValueError(f"scenario {name!r}: {key} takes a number")
        return {
            name: {k: x if k == INFLUENTS else _to_float(x) for k, x in o.items()}
            if isinstance(o, dict)
            else o
            for name, o in v.items()
        }

    @field_validator("sweep", mode="before")
    @classmethod
    def _int_sweep(cls, v):
        if not isinstance(v, dict):
            return v
        return {k: [_to_float(x) for x in o] if isinstance(o, list) else o for k, o in v.items()}

    @field_validator("t_obs", mode="before")
    @classmethod
    def _int_times(cls, v):
        return [_to_float(x) for x in v] if isinstance(v, list) else v

    @field_validator("t_span", mode="before")
    @classmethod
    def _int_span(cls, v):
        return tuple(_to_float(x) for x in v) if isinstance(v, (list, tuple)) else v

    @field_validator("sigma", "sigma_floor", mode="before")
    @classmethod
    def _int_sigma(cls, v):
        return [_to_float(x) for x in v] if isinstance(v, list) else _to_float(v)


_REQUIRED = {
    # A simulation needs streams or observables, either one (see _check_kind).
    "simulate": (),
    "fisher": ("free", "observables", "t_obs", "sigma"),
    "calibrate": ("free", "observables", "data"),
    "profile": ("free", "observables", "data", "profile", "grid"),
    "rank": ("free", "candidates", "t_obs"),
    "posterior": ("fit",),
    "evaluate": ("simulation",),
    # Scenarios or a sweep, either one, and what a simulation saves (_check_kind).
    "scenarios": (),
    # A design optimizes a batch reactor's experiments: it has no flowsheet form.
    "design": ("reactor",),
}


def _check_target(study: _Study, where: str) -> None:
    """A study studies the flowsheet (by default the project's) or a reactor."""
    if study.reactor is not None:
        if "flowsheet" in study.model_fields_set:
            raise StudyError(f"{where}: give a flowsheet or a reactor to study, not both")
        check_reactor_study(study, where)
    elif study.experiments or study.base_experiments or study.observed:
        raise StudyError(
            f"{where}: experiments and observed are the settings of a reactor study; "
            f"give the reactor (its model and conditions) in a reactor: block"
        )


def _a(word: str) -> str:
    """``word`` after its indefinite article (``"an evaluate"``, ``"a fisher"``)."""
    return f"{'an' if word[0] in 'aeiou' else 'a'} {word}"


def _check_source(study: _Study, where: str) -> None:
    """A study that reads another study's results (:data:`_SOURCES`) does so on
    that study's own plant or reactor: it names no target of its own."""
    source = _SOURCES[study.kind]
    name = getattr(study, source.field)
    if name is None or name == "":
        raise StudyError(f"{where}: {_a(study.kind)} study needs {source.field}")
    if study.reactor is not None or "flowsheet" in study.model_fields_set:
        raise StudyError(
            f"{where}: {_a(study.kind)} study {source.verb} {source.noun} of its {source.kind} "
            f"study, on that study's {source.target}; it takes no flowsheet or reactor of "
            f"its own"
        )
    if study.integrator is not None:
        raise StudyError(
            f"{where}: {_a(study.kind)} study {source.verb} {source.noun} of its {source.kind} "
            f"study, with that study's integrator settings; it takes none of its own"
        )
    if study.influents:
        raise StudyError(
            f"{where}: {_a(study.kind)} study {source.verb} {source.noun} of its {source.kind} "
            f"study, fed as that study feeds it; it takes no influents of its own"
        )
    if "/" in name or "\\" in name or name in (".", ".."):
        raise StudyError(
            f"{where}: {source.field} names a {source.kind} study of this project by its "
            f"name (the folder under studies/), not {name!r}"
        )


def _check_evaluate(study: _Study, where: str) -> None:
    """An evaluate (or scenarios) study's window, limits and aeration system
    are refused when read, not only when run."""
    if study.window is not None and not study.window[0] < study.window[1]:
        raise StudyError(f"{where}: window must run from an earlier time to a later one")
    try:
        limits_of(study)
    except ValueError as exc:
        raise StudyError(f"{where}: limits: {exc}") from None
    try:
        aeration_system_of(study)
    except ValueError as exc:
        raise StudyError(f"{where}: aeration_system: {exc}") from None


def _check_posterior(study: _Study, where: str) -> None:
    """A posterior study's sampler settings are refused when read, not only when run."""
    try:
        _sampler(study)
    except ValueError as exc:
        raise StudyError(f"{where}: {exc}") from None


def _check_kind(study: _Study, where: str) -> None:
    _check_settings(study, where)
    _check_fields(study, where)


def _check_fields(study: _Study, where: str) -> None:
    """Refuse a setting the study's kind does not use, which the run would ignore.

    A setting given its default is left alone, as for a reactor study's
    flowsheet settings: it changes nothing, and it lets a study written from
    another kind's settings turn one off (``laplace: false`` in a design).
    """
    allowed = KIND_FIELDS[study.kind] if study.reactor is None else REACTOR_KIND_FIELDS[study.kind]
    fields = type(study).model_fields
    unused = [
        name
        for name in fields
        if name not in (*allowed, "kind", "flowsheet")
        and getattr(study, name) != fields[name].get_default()
    ]
    if unused:
        target = "" if study.reactor is None else " of a reactor"
        raise StudyError(
            f"{where}: {_a(study.kind)} study{target} does not use {', '.join(unused)}; "
            f"remove {'it' if len(unused) == 1 else 'them'}"
        )


def _check_settings(study: _Study, where: str) -> None:
    if study.kind in _SOURCES:
        _check_source(study, where)
        if study.kind == "posterior":
            _check_posterior(study, where)
        else:
            _check_evaluate(study, where)
        return
    _check_target(study, where)
    check_integrator(study, where)
    if study.kind in ("simulate", "scenarios"):
        saves_states = study.time is not None and study.states != "none"
        if not (study.streams or study.observables or study.boundaries or saves_states):
            raise StudyError(
                f"{where}: {_a(study.kind)} study saves at least one stream, observable, "
                f"the plant's boundaries or, in time, a unit's state"
            )
        if study.kind == "scenarios":
            _check_evaluate(study, where)
            try:
                scenario_overrides(study)
                evaluation_settings(study, study.time is None, "each scenario is")
            except StudyError as exc:
                raise StudyError(f"{where}: {exc}") from None
        return
    required = _REQUIRED[study.kind] if study.reactor is None else REACTOR_REQUIRED[study.kind]
    missing = [
        name
        for name in required
        if getattr(study, name) is None or getattr(study, name) == [] or getattr(study, name) == ""
    ]
    if missing:
        raise StudyError(f"{where}: a {study.kind} study needs {', '.join(missing)}")
    if study.kind in _PLANNED and study.reactor is not None:
        _check_sigma_count(study, where)
    if study.kind in ("calibrate", "profile"):
        if any(o.channels is None for o in study.observables):
            raise StudyError(
                f"{where}: a {study.kind} study names the channels of each observable, so "
                f"each can be found in the data"
            )
        if study.estimate_sigma and study.sigma is not None:
            raise StudyError(f"{where}: give sigma or estimate_sigma, not both")
        if not study.estimate_sigma and study.sigma is None:
            raise StudyError(
                f"{where}: a {study.kind} study fits the likelihood of the data, so give "
                f"the measurement error (sigma) or estimate it (estimate_sigma)"
            )
        _check_sigma_count(study, where)


def _check_sigma_count(study: _Study, where: str) -> None:
    """A ``sigma`` list gives one error per measured channel (observed species)."""
    if not isinstance(study.sigma, list):
        return
    n_channels = (
        len(study.observed)
        if study.reactor is not None
        else sum(len(channel_names(_channels(o))) for o in study.observables)
    )
    if len(study.sigma) != n_channels:
        raise StudyError(
            f"{where}: sigma gives {len(study.sigma)} errors for {n_channels} measured "
            f"channel{'s' if n_channels != 1 else ''}; give one for all, or one per channel"
        )


def load_study(path) -> _Study:
    """Read and check a study's ``study.yaml``.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder (or its ``study.yaml``).

    Returns
    -------
    The validated study inputs.

    Raises
    ------
    StudyError
        If the file is missing or does not describe a study.
    """
    folder = _folder(path)
    where = str(folder / STUDY_FILE)
    try:
        data = load_yaml(read_yaml_text(folder / STUDY_FILE))
    except FileNotFoundError:
        raise StudyError(f"{where} does not exist") from None
    except NotUTF8Error as exc:
        raise StudyError(str(exc)) from None
    except yaml.YAMLError as exc:
        raise StudyError(f"{where} is not valid YAML: {exc}") from None
    if not isinstance(data, dict) or "study" not in data:
        raise StudyError(f"{where} has no 'study:' section")
    settings = data["study"]
    if isinstance(settings, dict) and "use_priors" not in settings and takes_use_priors(settings):
        settings = {**settings, "use_priors": _unstated_use_priors(folder)}
    try:
        study = _Study.model_validate(settings)
    except ValidationError as exc:
        lines = [
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors(include_url=False)
        ]
        raise StudyError(f"{where}:\n  " + "\n  ".join(lines)) from None
    _check_kind(study, where)
    return study


def _unstated_use_priors(folder: Path) -> bool:
    """What a fitting study's file means when it has no ``use_priors``.

    Off, unless the study was already run when the setting defaulted to on: it
    then keeps the meaning its results have. Every run since records the value it
    used, so a run record without one is from before, and a study run again keeps
    what it had. A record that cannot be read was cut short by an older aquakin.
    """
    try:
        run = _read_yaml(folder / RUN_FILE)
    except StudyError:
        return LEGACY_USE_PRIORS
    if run is None:
        return False
    return bool(run.get("use_priors", LEGACY_USE_PRIORS))


def _folder(path) -> Path:
    path = Path(path)
    return path.parent if path.name == STUDY_FILE else path


def _study_fingerprint(folder: Path, study: _Study) -> str:
    """What the study's own inputs are: its settings, and any file they read.

    A setting the study's kind does not take cannot affect its results, so its
    default must not either: when a default changes, such a setting is hashed at
    the value it had before, which keeps the fingerprint of every study already
    run.
    """
    settings = study.model_dump(mode="json")
    if not takes_use_priors(settings):
        settings["use_priors"] = LEGACY_USE_PRIORS
    if settings["integrator"] is None:
        # Left out unset, so a study written before studies took integrator
        # settings keeps its fingerprint (and its results stay current).
        del settings["integrator"]
    if settings["reactor"] is not None and settings["reactor"]["parameter_set"] is None:
        del settings["reactor"]["parameter_set"]  # likewise
    for block in (settings, settings["reactor"] or {}):
        given = block.get("integrator")
        if given is not None and given["reuse_jacobian"] is None:
            del given["reuse_jacobian"]  # likewise
    if settings["delta"] is None and not (study.kind == "profile" and study.estimate_sigma):
        # The default was 1.92, and still is where the noise is given: the results
        # stay current. With an estimated noise the interval is another one.
        settings["delta"] = PROFILE_RISE_95
    inputs: dict[str, Any] = {"study": settings}
    files = {"data": study.data}
    if study.initial_state not in ("default", "steady"):
        files["initial_state"] = study.initial_state
    files |= {f"influents.{name}": table for name, table in study.influents.items()}
    files |= {
        f"scenarios.{name}.influents.{unit}": table
        for name, tables in scenario_influents(study).items()
        for unit, table in tables.items()
    }
    for key, rel in files.items():
        if rel is not None and (folder / rel).is_file():
            inputs[key] = hashlib.sha256((folder / rel).read_bytes()).hexdigest()
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _read_yaml(path: Path) -> dict | None:
    """A study record (``run.yaml``, ``frozen.yaml``, ...) as a mapping, or
    ``None`` when there is none; a record that is not readable YAML is a
    :class:`StudyError` naming the file."""
    if not path.is_file():
        return None
    try:
        data = load_yaml(read_yaml_text(path))
    except NotUTF8Error as exc:
        raise StudyError(str(exc)) from None
    except yaml.YAMLError as exc:
        raise StudyError(f"{path} is not readable YAML: {exc}") from None
    return data if isinstance(data, dict) else None


def _inputs(folder: Path, study: _Study) -> tuple[dict[str, str], str]:
    """What the study's target simulates: its inputs' fingerprints by name (the
    flowsheet, each model and table), and one fingerprint of them all."""
    from aquakin.plant.spec import spec_fingerprint, spec_inputs

    if study.kind in _SOURCES:
        return _source_inputs(folder, study)
    if study.reactor is not None:
        return reactor_inputs(folder, study, frozen=(folder / FROZEN_FILE).is_file())
    spec = _flowsheet(folder, study)
    with explaining_older_snapshot(spec.parent):
        return spec_inputs(spec), spec_fingerprint(spec)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


@dataclass
class StudyStatus:
    """Where a study stands.

    Attributes
    ----------
    state : {"not run", "fresh", "stale", "damaged", "failed", "cancelled"}
        ``"fresh"``: the results are those of the study's inputs and plant.
        ``"stale"``: something they were computed from has changed (see
        ``reasons``). ``"damaged"``: a result file is missing or was edited.
        ``"failed"``: the last run ended in an error (``reasons`` holds it).
        ``"cancelled"``: the last run was stopped before it finished.
    frozen : bool
        Whether the study runs on its snapshot.
    reasons : list of str
        Why the study is stale, damaged or failed.
    notes : list of str
        What changed without making it stale (the aquakin version).
    running : dict or None
        ``None``, or the run in progress, whichever program started it: when it
        started and its latest progress (see
        :func:`aquakin.study.running.run_state`). ``state`` is meanwhile that of
        the results the study had before the run.
    warnings : list of dict or None
        What the run that ``state`` describes warned about, each distinct
        warning once: its ``"class"`` and ``"message"``, or, past ten messages
        of one class, how many more were ``"left_out"``. Empty when it warned
        about nothing; ``None`` when that was not recorded (a run by an aquakin
        that did not yet, or no run).
    """

    state: str
    frozen: bool
    reasons: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    running: dict | None = None
    warnings: list[dict] | None = None

    @property
    def has_results(self) -> bool:
        """Whether the last run finished, so there are results to show or replace."""
        return self.state in RESULT_STATES


def _changed_inputs(before: dict, now: dict) -> list[str]:
    out = []
    for key in sorted(set(before) | set(now)):
        if key not in now:
            out.append(f"{_describe(key)} is no longer used")
        elif key not in before:
            out.append(f"{_describe(key)} is new")
        elif before[key] != now[key]:
            out.append(f"{_describe(key)} has changed")
    return out


def _describe(key: str) -> str:
    for source in _SOURCES.values():
        if key.startswith(source.key):
            rest = key[len(source.key) :]
            what = {"results": source.noun, "settings": "the setup"}.get(rest) or _describe(rest)
            return f"{what} of the {source.kind} study it {source.verb}"
    if key == "flowsheet":
        return "the flowsheet"
    kind, _, name = key.partition(":")
    if kind == "model":
        return f"model '{name}'"
    if kind == "data":
        return f"data table '{name}'"
    if kind == "parameters":  # a model entry's own ``parameters:`` in the flowsheet
        return f"the flowsheet's parameter list for model '{name}'"
    unit, _, setting = name.partition(".")
    if setting:  # a unit setting held as a table (a sensor's noise)
        return f"the {setting} table of '{unit}'"
    return f"the influent table of '{name}'"


def check_study(path) -> StudyStatus:
    """Whether a study's results still are those of its inputs and its plant.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.

    Returns
    -------
    StudyStatus
    """
    from aquakin.plant.spec import aquakin_version

    folder = _folder(path)
    study = load_study(folder)
    frozen = _read_yaml(folder / FROZEN_FILE)
    running = run_state(folder)
    try:
        run = _read_yaml(folder / RUN_FILE)
    except StudyError as exc:
        # A record cut short (a crash while an older aquakin wrote it): the
        # results cannot be checked, so the study is damaged and runs again
        # with replace=True.
        return StudyStatus("damaged", frozen is not None, [str(exc)], running=running)
    if run is None:
        return StudyStatus("not run", frozen is not None, running=running)
    status = StudyStatus("fresh", frozen is not None, running=running, warnings=run.get("warnings"))
    attempt = _read_yaml(folder / ATTEMPT_FILE)
    if attempt is not None:
        what = "was cancelled" if attempt.get("outcome") == "cancelled" else "failed"
        error = "" if attempt.get("outcome") == "cancelled" else f" ({attempt.get('error')})"
        status.notes.append(
            f"the last run, started {attempt.get('started')}, {what}{error}; these are the "
            f"results of the run before"
        )
        status.notes.extend(
            f"the last run warned before it ended: {warning_text(w)}"
            for w in attempt.get("warnings") or []
        )
    if run.get("aquakin") != aquakin_version():
        status.notes.append(
            f"run with aquakin {run.get('aquakin')}; this is aquakin {aquakin_version()}"
        )
    if run.get("outcome") == "cancelled":
        status.state = "cancelled"
        return status
    if run.get("outcome") != "finished":
        status.state = "failed"
        status.reasons.append(str(run.get("error", "the run did not finish")))
        return status
    for rel, digest in (run.get("results") or {}).items():
        target = folder / rel
        if not target.is_file():
            status.reasons.append(f"{rel} is missing")
        elif hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            status.reasons.append(f"{rel} has been edited")
    if status.reasons:
        status.state = "damaged"
        return status
    if run.get("study") != _study_fingerprint(folder, study):
        status.reasons.append("the study's settings have changed")
    if frozen is not None:
        if run.get("spec_fingerprint") != frozen.get("spec_fingerprint"):
            status.reasons.append("the study was frozen on another plant than its results'")
    else:
        target = (
            f"{_SOURCES[study.kind].kind} study it {_SOURCES[study.kind].verb}"
            if study.kind in _SOURCES
            else "flowsheet"
            if study.reactor is None
            else "reactor's model or data"
        )
        try:
            now = _inputs(folder, study)[0]
        except (OSError, ValueError, yaml.YAMLError) as exc:
            now = None
            status.reasons.append(f"the {target} cannot be read: {exc}")
        if now is not None:
            status.reasons.extend(_changed_inputs(run.get("spec_inputs") or {}, now))
    if status.reasons:
        status.state = "stale"
    return status


# ---------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------


def _index_inputs(folder: Path, study: _Study) -> IndexInputs:
    """What a study's results index needs beyond its files (:mod:`aquakin.plant.saved.index`):
    the streams (or experiments) its series are named after, the flowsheet
    their units come from, the unit of their times, and its observations."""
    if study.reactor is not None:
        names = experiment_names(study)
        if study.kind != "calibrate":
            return IndexInputs(study.kind, names, None, study.time_unit)

        def observed():
            return observed_data(folder, study)

        return IndexInputs(study.kind, names, None, study.time_unit, observed)
    if study.kind in _SOURCES:  # its tables are named by parameter or limit, not by stream
        return IndexInputs(study.kind)
    flowsheet = _flowsheet(folder, study)
    if study.kind == "simulate":
        return simulate_index_inputs(flowsheet, study)
    if study.kind == "scenarios":  # each run's tables are indexed in its own folder
        return IndexInputs(study.kind, [], flowsheet)
    groups = list(dict.fromkeys(o.stream for o in study.observables))
    if study.kind != "calibrate":
        return IndexInputs(study.kind, groups, flowsheet, study.time_unit)
    names = [f"{o.stream}.{n}" for o in study.observables for n in channel_names(_channels(o))]
    data = folder / study.data if study.data else None

    def observations():
        plant = flowsheet_plant(flowsheet)
        units = {} if plant is None else _data_units(study, plant)
        return plant_observations(data, names, units)

    return IndexInputs(study.kind, groups, flowsheet, study.time_unit, observations)


def _span(study: _Study, t) -> tuple[float, float]:
    """The span a flowsheet analysis runs its plant over: the study's ``t_span``,
    else from 0 to the last time of ``t``, so the study's initial state is the
    plant's at 0 (as in a simulation and in ``fitted.csv``), not at the first
    sampling time."""
    return study.t_span or default_t_span(t)


def _run_fisher(plant, folder: Path, study: _Study, params, y0, out: Path, progress) -> list[Path]:
    import numpy as np

    from aquakin.plant import plant_fisher_information

    observables = [_channels(o) for o in study.observables]
    t_obs = _times(study.t_obs)
    fim = plant_fisher_information(
        plant,
        observables,
        np.asarray(t_obs),
        list(study.free),
        sigma=study.sigma,
        relative_sigma=study.relative_sigma,
        sigma_floor=study.sigma_floor,
        t_span=_span(study, t_obs),
        y0=y0,
        params=params,
        mode=study.sensitivity,
        time_unit=study.time_unit,
        transforms=dict(study.transforms) or None,
        progress=progress,
        **design_arguments(study),
    )
    return _write_fisher_files(out, fim, named_parameters(plant, params))


def _observations(folder: Path, study: _Study, plant):
    """``(t, observations (n_t, n_channels), channel names)`` from the study's data
    table, in the units the plant's channels are in (a column whose header
    states another is converted). A temperature column whose values read as
    Celsius, though its header does not say so, is refused."""
    import numpy as np

    from aquakin.core.temperature import refuse_temperature_on_other_scale

    assert study.data is not None, "_check_kind requires data of a calibrate or profile study"
    names = [
        f"{o.stream}.{name}" for o in study.observables for name in channel_names(_channels(o))
    ]
    t, observations = _read_observations(
        folder / study.data, names, "data", _data_units(study, plant)
    )
    for j, name in enumerate(names):
        if name.rpartition(".")[2] == "T":
            column = observations[:, j]
            try:
                refuse_temperature_on_other_scale(
                    column[np.isfinite(column)], "kelvin", what=f"column {name}"
                )
            except ValueError as exc:
                raise StudyError(
                    f"data: {exc} Or head the column '{name} [°C]', and it is converted."
                ) from None
    return t, observations, names


def _data_units(study: _Study, plant) -> dict[str, str]:
    """The unit each column of the study's data is read (and fitted) in, by
    ``<stream>.<channel>``, and ``t``'s; see :func:`data_units`."""
    units, clock = plant_units(plant, list(dict.fromkeys(o.stream for o in study.observables)))
    for o in study.observables:
        if o.stream in units:
            units[o.stream] |= measured_units(plant, o.stream, _channels(o).channels)
    return data_units(units, clock, study.time_unit)


def _observed_sigma(folder: Path, study: _Study, plant, names: list[str]):
    """The measurement error of what :func:`_observations` gives, in its units."""
    assert study.data is not None, "_check_kind requires data of a calibrate or profile study"
    return _data_sigma(study, folder / study.data, names, _data_units(study, plant))


def _fit_arguments(study: _Study, t, sigma, params, y0, progress, start=None) -> dict:
    return dict(
        observables=[_channels(o) for o in study.observables],
        t_span=_span(study, t),
        y0=y0,
        params=params,
        time_unit=study.time_unit,
        progress=progress,
        **_fit_options(study, sigma, start),
        **fit_arguments(study),
    )


def _fit_plant(plant, folder: Path, study: _Study, params, y0, progress, start=None):
    """A calibrate study's fit of its plant: ``(result, t, channel names)``.

    With ``start`` (the saved optimum), it re-enters the fit there, with a
    Laplace posterior whatever the study asks, for a posterior study to sample.
    """
    from aquakin.plant import calibrate_plant

    t, observations, names = _observations(folder, study, plant)
    sigma = _observed_sigma(folder, study, plant, names)
    arguments = _fit_arguments(study, t, sigma, params, y0, progress, start)
    result = calibrate_plant(
        plant,
        observations,
        t,
        list(study.free),
        laplace=study.laplace or start is not None,
        **arguments,
    )
    return result, t, names


def _run_calibrate(
    plant, folder: Path, study: _Study, params, y0, out: Path, progress
) -> list[Path]:
    import numpy as np

    result, t, names = _fit_plant(plant, folder, study, params, y0, progress)
    fitted = np.asarray(result.params)
    # The saved-fit format load_calibration reads, its noise keyed by channel
    # and in the unit each channel's data was fitted in.
    units = _data_units(study, plant)
    save_calibration(
        result, out, outputs=names, output_units={n: units[n] for n in names if n in units}
    )
    written = sorted(out.iterdir())
    # The fitted plant's channels at the observation times, beside the data.
    sol = plant.solve(
        _span(study, t),
        t_eval=t,
        params=fitted,
        y0=y0,
        time_unit=study.time_unit,
        **solve_arguments(study),
    )
    observables = [_channels(o) for o in study.observables]
    written.append(
        write_trajectory(
            out / FITTED_FILE, sol.t, measured_columns(plant, sol, observables, fitted)
        )
    )
    return written


def _run_profile(plant, folder: Path, study: _Study, params, y0, out: Path, progress) -> list[Path]:
    import numpy as np

    from aquakin.plant import plant_profile_likelihood

    assert study.profile is not None, "_check_kind requires profile of a profile study"
    t, observations, names = _observations(folder, study, plant)
    sigma = _observed_sigma(folder, study, plant, names)
    arguments = _fit_arguments(study, t, sigma, params, y0, progress)
    prof = plant_profile_likelihood(
        plant,
        observations,
        t,
        list(study.free),
        grid=np.asarray(_times(study.grid)),
        profile_param=study.profile,
        delta=study.delta,
        **arguments,
    )
    return _write_profile_files(out, study, prof)


def _sensor_set(candidate: _Candidate):
    from aquakin.plant import SensorSet

    return SensorSet(
        [_channels(o) for o in candidate.observables],
        sigma=candidate.sigma,
        relative_sigma=candidate.relative_sigma,
        sigma_floor=candidate.sigma_floor,
        name=candidate.name,
    )


def _run_rank(plant, folder: Path, study: _Study, params, y0, out: Path, progress) -> list[Path]:
    import numpy as np

    from aquakin.plant import plant_rank_sensor_sets
    from aquakin.utils.result_files import write_table

    t_obs = _times(study.t_obs)
    ranked = plant_rank_sensor_sets(
        plant,
        [_sensor_set(c) for c in study.candidates],
        np.asarray(t_obs),
        list(study.free),
        base=None if study.base is None else _sensor_set(study.base),
        criterion=study.criterion,
        params=params,
        t_span=_span(study, t_obs),
        y0=y0,
        mode=study.sensitivity,
        time_unit=study.time_unit,
        transforms=dict(study.transforms) or None,
        progress=progress,
        **design_arguments(study),
    )
    written = [
        write_table(
            out / RANKING_FILE,
            {
                "rank": list(range(1, len(ranked) + 1)),
                "candidate": [study.candidates[c.index].name for c in ranked],
                study.criterion: [c.value for c in ranked],
                "improvement": [c.improvement for c in ranked],
            },
        ),
        write_named_values(out / PARAMETERS_FILE, named_parameters(plant, params)),
    ]
    return written


#: Each flowsheet kind's analysis of the plant the study builds,
#: ``(plant, folder, study, params, y0, out, progress) -> files``.
_PLANT_RUNNERS = {
    "simulate": _run_simulate,
    "fisher": _run_fisher,
    "calibrate": _run_calibrate,
    "profile": _run_profile,
    "rank": _run_rank,
}


def _on_plant(analysis):
    """A flowsheet kind's analysis as its run: build the study's plant from its
    flowsheet, then analyze it."""

    def run(folder: Path, study: _Study, out: Path, progress) -> list[Path]:
        from aquakin.progress import report

        report(progress, "setup", 0, None, "building the plant")
        plant, params, y0 = _plant_set_up(folder, study)
        return analysis(plant, folder, study, params, y0, out, progress)

    return run


# ---------------------------------------------------------------------------
# Studies that read another study's results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Source:
    """How a kind of study reads another study's results, and how its messages
    say so.

    Attributes
    ----------
    field : str
        The setting that names the other study (``fit``).
    kind : str
        The kind that study must be (``calibrate``).
    key : str
        The prefix of that study's inputs among this one's (``fit/model:x``).
    snapshot : str
        The folder of its frozen copy inside this study's snapshot.
    verb, noun, target, gerund, imperative : str
        The words of the messages: this study ``verb``s ``noun`` of its source,
        on that study's ``target``; a source that is not fresh is run "before
        ``gerund``", a running one "``imperative`` after".
    """

    field: str
    kind: str
    key: str
    snapshot: str
    verb: str
    noun: str
    target: str
    gerund: str
    imperative: str


#: The kinds of study that read another study's results, and how.
_SOURCES = {
    "posterior": _Source(
        "fit",
        "calibrate",
        "fit/",
        FIT_SNAPSHOT,
        "samples",
        "the fit",
        "plant or reactor",
        "sampling its fit",
        "sample it",
    ),
    "evaluate": _Source(
        "simulation",
        "simulate",
        "simulation/",
        SIMULATION_SNAPSHOT,
        "evaluates",
        "the run",
        "plant",
        "evaluating them",
        "evaluate it",
    ),
}


def _source_of(folder: Path, study: _Study) -> tuple[Path, _Study]:
    """The study whose results ``study`` reads: its folder (the frozen copy in
    the snapshot when ``study`` is frozen) and its settings.

    Raises
    ------
    StudyError
        If there is no such study, or it is not of the kind ``study`` reads.
    """
    source = _SOURCES[study.kind]
    name = getattr(study, source.field)
    assert name is not None, "_check_source requires it"
    if (folder / FROZEN_FILE).is_file():
        source_folder = folder / SNAPSHOT / source.snapshot
    else:
        source_folder = folder.parent / name
    if not (source_folder / STUDY_FILE).is_file():
        raise StudyError(f"{source.field}: this project has no study {name!r}")
    source_study = load_study(source_folder)
    if source_study.kind != source.kind:
        raise StudyError(
            f"{source.field}: {name!r} is {_a(source_study.kind)} study; {_a(study.kind)} study "
            f"{source.verb} {source.noun} of a {source.kind} study"
        )
    return source_folder, source_study


def _source_inputs(
    folder: Path, study: _Study, source_folder: Path | None = None
) -> tuple[dict[str, str], str]:
    """The inputs of a study that reads another's results: that study's own
    (its flowsheet or reactor), its settings, and the results read, each
    prefixed with :attr:`_Source.key`, so rerunning that study, or changing
    what it runs, makes this one stale. ``source_folder`` reads them from that
    copy of it (a snapshot being made)."""
    key = _SOURCES[study.kind].key
    if source_folder is None:
        source_folder, source_study = _source_of(folder, study)
    else:
        source_study = load_study(source_folder)
    source_inputs, _ = _inputs(source_folder, source_study)
    run = _read_yaml(source_folder / RUN_FILE) or {}
    results = json.dumps(run.get("results") or {}, sort_keys=True)
    inputs = {key + name: value for name, value in source_inputs.items()}
    inputs[key + "settings"] = _study_fingerprint(source_folder, source_study)
    inputs[key + "results"] = hashlib.sha256(results.encode()).hexdigest()
    text = json.dumps(inputs, sort_keys=True, separators=(",", ":"))
    return inputs, hashlib.sha256(text.encode()).hexdigest()


def _fresh_source(folder: Path, study: _Study) -> tuple[Path, _Study]:
    """The study whose results ``study`` reads, refused unless they are fresh
    and no run of it is in progress (it would replace them while they are read)."""
    source = _SOURCES[study.kind]
    name = getattr(study, source.field)
    source_folder, source_study = _source_of(folder, study)
    status = check_study(source_folder)
    if status.state != "fresh":
        why = "; ".join(status.reasons)
        raise StudyError(
            f"{source.field}: the {source.kind} study {name!r} is {status.state}"
            + (f" ({why})" if why else "")
            + f"; run it, so its results are fresh, before {source.gerund}"
        )
    if run_state(source_folder) is not None:
        raise StudyError(
            f"{source.field}: the {source.kind} study {name!r} is running; "
            f"{source.imperative} after"
        )
    return source_folder, source_study


# ---------------------------------------------------------------------------
# Posterior: sampling a calibrate study's fit
# ---------------------------------------------------------------------------


def _run_posterior(folder: Path, study: _Study, out: Path, progress) -> list[Path]:
    """Sample a calibrate study's fit: re-enter its fit at the saved optimum
    (the same plant or reactor, data and settings, so the same objective) for
    the fit record the sampler needs, then sample that posterior."""
    from aquakin.integrate.calibration.saved import read_calibration
    from aquakin.progress import report

    fit_folder, fit_study = _fresh_source(folder, study)
    if fit_study.reactor is not None:
        # Only its optimum is used, not the standard deviations of an older fit.
        start = read_calibration(fit_folder / RESULTS)["params"]
        result, samples = sample_reactor_fit(fit_folder, fit_study, start, study, progress)
    else:
        report(progress, "setup", 0, None, "building the plant")
        plant, params, y0 = _plant_set_up(fit_folder, fit_study)
        # A plant fit saves every plant parameter by name, the fitted ones at the optimum.
        start = plant.parameter_values(read_named_values(fit_folder / RESULTS / PARAMETERS_FILE))
        report(progress, "fit", 0, 1, "re-entering the fit at its optimum")
        result, _, _ = _fit_plant(plant, fit_folder, fit_study, params, y0, progress, start)
        samples = plant.sample_posterior(
            result, config=_sampler(study), prior_space=study.prior_space, progress=progress
        )
    return _write_posterior_files(out, study, samples, result)


def _run_evaluate(folder: Path, study: _Study, out: Path, progress) -> list[Path]:
    """Evaluate a simulate study's results, on the plant it ran."""
    sim_folder, sim_study = _fresh_source(folder, study)
    return run_evaluation(
        sim_folder, study_plant(sim_folder, sim_study), sim_study, study, out, progress
    )


#: Each kind's run of a study that has no reactor, ``(folder, study, out,
#: progress) -> files``: the flowsheet kinds on the study's plant, and the
#: posterior and the evaluation on the plant (or reactor) of the study they
#: read. A reactor study of any kind runs through
#: :func:`~aquakin.study.reactor.run_reactor_study`, the only run of a design
#: (which always has one).
_RUNNERS = {
    **{kind: _on_plant(analysis) for kind, analysis in _PLANT_RUNNERS.items()},
    "posterior": _run_posterior,
    "evaluate": _run_evaluate,
    "design": run_reactor_study,
    "scenarios": run_scenarios,
}


def run_study(path, *, replace: bool = False, progress=None) -> StudyStatus:
    """Run a study and write its results and the record of the run.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    replace : bool, optional
        Replace results already there. Without it a study that has results is
        refused, so they are not lost by accident: copy the study first
        (:func:`copy_study`) to keep them.
    progress : callable, optional
        Passed to the analysis (see :mod:`aquakin.progress`); raising
        :class:`aquakin.Cancelled` from it stops the run, which is then
        recorded as cancelled. Whatever is passed, the run also holds
        ``running.yaml`` in the study folder, so a second run of the study is
        refused, any program can follow its progress (:func:`check_study`'s
        ``running``) and cancel it (:func:`aquakin.study.cancel_study`).

    Returns
    -------
    StudyStatus
        ``"fresh"`` after a successful run.

    Raises
    ------
    StudyError
        If the study has results and ``replace`` is not set, is already
        running, or cannot be read. A failure during the run itself is recorded in ``run.yaml`` and
        re-raised.
    """
    folder = _folder(path)
    load_study(folder)  # a folder that is no study is refused before anything is written
    with RunLock(folder) as run:

        def report(p):
            run.report(p)  # records it, and stops a run cancelled from elsewhere
            if progress is not None:
                progress(p)

        _run_held(folder, replace, report)
    return check_study(folder)  # once released: the run is no longer in progress


def refuse_replacing_results(folder: Path, replace: bool) -> bool:
    """Whether a study has results, refused unless they are to be replaced.

    The one check of :func:`run_study` and of every front end that starts a
    run elsewhere (the assistant's ``run_study`` tool), so each refuses the
    same studies with the same message.

    Parameters
    ----------
    folder : Path
        The study folder.
    replace : bool
        Whether the run may replace the results the study has.

    Returns
    -------
    bool
        True when the study has results (a finished run, or a run record that
        cannot be read): ``replace`` is then set.

    Raises
    ------
    StudyError
        If the study has results and ``replace`` is not set.
    """
    try:
        previous = _read_yaml(folder / RUN_FILE)
        has_results = previous is not None and previous.get("outcome") == "finished"
    except StudyError:
        has_results = True  # damaged: replaced only with replace=True
    if has_results and not replace:
        raise StudyError(
            f"study {folder.name} already has results; run it with replace=True to replace "
            f"them, or --replace on the command line (copy the study first to keep them)"
        )
    return has_results


def _run_held(folder: Path, replace: bool, progress) -> None:
    """:func:`run_study`'s run, once it holds the study's :class:`RunLock`."""
    with collect_warnings() as raised:
        _run_recorded(folder, replace, progress, raised)


def _run_recorded(folder: Path, replace: bool, progress, raised: list[dict]) -> None:
    """:func:`_run_held`'s run and its record, which keeps the warnings in ``raised``."""
    from aquakin.plant.spec import aquakin_version

    study = load_study(folder)
    out = folder / RESULTS
    has_results = refuse_replacing_results(folder, replace)
    inputs, fingerprint = _inputs(folder, study)
    record: dict[str, Any] = {
        "started": _now(),
        "aquakin": aquakin_version(),
        "spec_fingerprint": fingerprint,
        "spec_inputs": inputs,
        "study": _study_fingerprint(folder, study),
        **({"use_priors": study.use_priors} if takes_use_priors(vars(study)) else {}),
    }
    # The run writes beside the results it would replace, which stay until it
    # succeeds: a run that fails, is cancelled or is killed loses nothing.
    partial = folder / PARTIAL
    if partial.exists():
        shutil.rmtree(partial)  # left by a run that was killed
    try:
        # The project's style for every CSV table the run writes (a study is
        # <project>/studies/<name>).
        with csv_style(project_csv_style(folder.parent.parent)):
            if study.reactor is not None:
                written = run_reactor_study(folder, study, partial, progress)
            else:
                written = _RUNNERS[study.kind](folder, study, partial, progress)
    except BaseException as exc:
        from aquakin.progress import Cancelled

        cancelled = isinstance(exc, Cancelled)
        record |= {
            "finished": _now(),
            "outcome": "cancelled" if cancelled else "failed",
            "error": "cancelled" if cancelled else f"{type(exc).__name__}: {exc}",
            "warnings": raised,
        }
        shutil.rmtree(partial, ignore_errors=True)
        if has_results:
            write_yaml(folder / ATTEMPT_FILE, record)  # the results stand
        else:
            if out.exists():
                shutil.rmtree(out)  # files no finished run recorded
            write_yaml(folder / RUN_FILE, record)
        raise
    written.extend(write_summaries(partial, _index_inputs(folder, study)))
    digests = {
        (Path(RESULTS) / p.relative_to(partial)).as_posix(): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in written
    }
    if out.exists():
        shutil.rmtree(out)
    partial.rename(out)
    (folder / ATTEMPT_FILE).unlink(missing_ok=True)
    record |= {
        "finished": _now(),
        "outcome": "finished",
        "warnings": raised,
        "results": digests,
    }
    write_yaml(folder / RUN_FILE, record)


# ---------------------------------------------------------------------------
# Freezing, unfreezing and copying
# ---------------------------------------------------------------------------


def _freeze_plant(folder: Path, study: _Study, snapshot: Path) -> None:
    """Write the flowsheet into ``snapshot`` with every model flattened: the
    values of a published parameter set are in the model's file, so the snapshot
    names none and keeps the numbers it ran with whatever becomes of the set."""
    from aquakin.plant.spec import _located, load_spec_file, write_spec

    source = (folder / study.flowsheet).resolve()
    spec = load_spec_file(source)
    (snapshot / "models").mkdir(parents=True)
    models = {}
    for name, ref in (spec.get("models") or {}).items():
        flat = snapshot / "models" / f"{name}.yaml"
        if ref.get("source", "shipped") != "shipped":
            ref = {**ref, "source": str(_located(ref["source"], source.parent, name))}
        flat.write_text(_flattened(ref, name, source.parent), encoding="utf-8")
        models[name] = {"source": str(flat)}
        if ref.get("source", "shipped") == "shipped":
            models[name]["copy_of"] = "shipped"
        if ref.get("parameters"):
            models[name]["parameters"] = ref["parameters"]
    write_spec(dict(spec, models=models), snapshot / SPEC_FILE, base_dir=source.parent)


def _freeze_source(folder: Path, study: _Study, snapshot: Path) -> None:
    """Put a frozen copy of the study whose results ``study`` reads, results
    included, in its snapshot (``snapshot/fit/`` for a posterior study), so
    ``study``'s results keep the ones they were computed from, and what those
    were computed on. The copy is frozen beside the original first, where its
    relative paths still resolve."""
    name = _SOURCES[study.kind].snapshot
    source_folder, _ = _source_of(folder, study)
    beside = folder.parent / f".{folder.name}.{name}"
    shutil.rmtree(beside, ignore_errors=True)
    shutil.copytree(
        source_folder, beside, ignore=shutil.ignore_patterns(PARTIAL, RUNNING_FILE, CANCEL_FILE)
    )
    try:
        if not (beside / FROZEN_FILE).is_file():
            freeze_study(beside)
        snapshot.mkdir(parents=True)
        shutil.move(beside, snapshot / name)
    finally:
        shutil.rmtree(beside, ignore_errors=True)


def freeze_study(path) -> dict:
    """Freeze a study on a snapshot of what it studies as that is now.

    The snapshot (``snapshot/``) of a flowsheet study holds the flowsheet, every
    influent table, and every model flattened (its ``extends`` chain merged in,
    shipped models included); that of a reactor study, its model flattened and
    its data tables; that of a posterior study, a frozen copy of the calibrate
    study it samples, results included (``snapshot/fit/``). No edit to the
    project and no new shipped model then changes what the study runs. A later
    aquakin still runs it with its own code, and may refuse an old snapshot.
    Results already there stay, and stay fresh only if they were computed on the
    same plant or reactor.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.

    Returns
    -------
    dict
        The freeze record (also written to ``frozen.yaml``).

    Raises
    ------
    StudyError
        If the study is already frozen.
    """
    from aquakin.plant.spec import aquakin_version, spec_fingerprint, spec_inputs

    # The snapshot's flowsheet is written with paths relative to itself, which
    # are worked out from where it is, not from the folder this runs in.
    folder = _folder(path).resolve()
    refuse_while_running(folder, "freeze")
    study = load_study(folder)
    if (folder / FROZEN_FILE).exists():
        raise StudyError(f"study {folder.name} is already frozen")
    snapshot = folder / SNAPSHOT
    if snapshot.exists():
        shutil.rmtree(snapshot)
    try:
        if study.kind in _SOURCES:
            source = _SOURCES[study.kind]
            _freeze_source(folder, study, snapshot)
            origin = getattr(study, source.field)
            inputs, fingerprint = _source_inputs(folder, study, snapshot / source.snapshot)
        elif study.reactor is not None:
            freeze_reactor(folder, study, snapshot)
            origin = study.reactor.model
            inputs, fingerprint = reactor_inputs(folder, study, frozen=True)
        else:
            _freeze_plant(folder, study, snapshot)
            origin = study.flowsheet
            inputs = spec_inputs(snapshot / SPEC_FILE)
            fingerprint = spec_fingerprint(snapshot / SPEC_FILE)
        record = {
            "frozen": _now(),
            "aquakin": aquakin_version(),
            "from": origin,
            "spec_fingerprint": fingerprint,
            "spec_inputs": inputs,
        }
    except BaseException:
        shutil.rmtree(snapshot, ignore_errors=True)
        raise
    write_yaml(folder / FROZEN_FILE, record)
    return record


def unfreeze_study(path, *, discard_results: bool = False) -> None:
    """Make a frozen study follow the project's flowsheet again.

    Its snapshot is deleted, and so are its results and run record, since they
    were computed on the snapshot. Copy the study first (:func:`copy_study`) to
    keep them.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    discard_results : bool
        Must be ``True`` when the study has results: unfreezing deletes them.

    Raises
    ------
    StudyError
        If the study is not frozen, or has results and ``discard_results`` is
        not set.
    """
    folder = _folder(path)
    refuse_while_running(folder, "unfreeze")
    load_study(folder)
    if not (folder / FROZEN_FILE).exists():
        raise StudyError(f"study {folder.name} is not frozen")
    has_results = (folder / RESULTS).exists() or (folder / RUN_FILE).exists()
    if has_results and not discard_results:
        raise StudyError(
            f"unfreezing study {folder.name} deletes its results, which were computed on its "
            f"snapshot; copy the study first to keep them, then unfreeze with "
            f"discard_results=True"
        )
    shutil.rmtree(folder / RESULTS, ignore_errors=True)
    shutil.rmtree(folder / PARTIAL, ignore_errors=True)
    (folder / RUN_FILE).unlink(missing_ok=True)
    (folder / ATTEMPT_FILE).unlink(missing_ok=True)
    shutil.rmtree(folder / SNAPSHOT, ignore_errors=True)
    (folder / FROZEN_FILE).unlink()


def copy_study(path, name: str) -> Path:
    """Copy a study, with its results and any snapshot, beside it under ``name``.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    name : str
        The copy's folder name (letters, digits, ``_`` and ``-``).

    Returns
    -------
    pathlib.Path
        The new study folder.

    Raises
    ------
    StudyError
        If ``name`` is not a valid name or a study of that name exists.
    """
    from aquakin.plant.errors import NAME_PATTERN

    folder = _folder(path)
    load_study(folder)
    if not NAME_PATTERN.match(name):
        raise StudyError(
            f"study name {name!r} must start with a letter or '_' and hold only letters, "
            f"digits, '_' and '-'"
        )
    dest = folder.parent / name
    if dest.exists():
        raise StudyError(f"{dest} already exists")
    shutil.copytree(folder, dest, ignore=shutil.ignore_patterns(PARTIAL, RUNNING_FILE, CANCEL_FILE))
    return dest
