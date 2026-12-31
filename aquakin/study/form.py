"""What a front end needs to let a person set up a study.

:func:`study_form` describes every setting of ``study.yaml``: its type (which a
front end turns into a widget), help text, default, and the study kinds that
use it. :func:`plant_choices` lists what a study of one flowsheet may name: its
streams, its parameters, and the channels each stream can measure.
:func:`create_study` and :func:`update_study` write a study from plain settings,
checked exactly as :func:`~aquakin.study.run_study` reads them, and copy any
data or initial-state file into the study folder so the study holds its own
inputs.
"""

from __future__ import annotations

import math
import os
import shutil
from pathlib import Path
from typing import Any

from aquakin.core.temperature import ZERO_CELSIUS
from aquakin.plant.cost import default_prices
from aquakin.plant.performance import BASES, EvaluationSettings
from aquakin.plant.saved.index import finite, model_of, read_index, stream_units
from aquakin.plant.saved.saving import plant_outlets, state_positions
from aquakin.plant.stream_reading import stream_names
from aquakin.study.common import (
    COMPLIANCE_FILE,
    DESIGN_FILE,
    DRAWS_FILE,
    EVALUATION_FILE,
    FISHER_FILE,
    FISHER_SUMMARY_FILE,
    FIT_FILE,
    KIND_FIELDS,
    MEASURED_STEADY_FILE,
    POSTERIOR_FILE,
    PROFILE_FILE,
    PROFILE_SUMMARY_FILE,
    RANKING_FILE,
    REACTOR_KIND_FIELDS,
    RESULTS,
    SCENARIOS_DIR,
    STREAMS_STEADY_FILE,
    STUDIES_DIR,
    STUDY_FILE,
    StudyError,
    takes_use_priors,
)
from aquakin.study.evaluation import _AerationSystem, _Costs
from aquakin.study.integrator import PlantIntegrator
from aquakin.study.reactor import REQUIRED as REACTOR_REQUIRED
from aquakin.study.running import refuse_while_running
from aquakin.study.scenarios import INFLUENTS, scenario_comparison, scenario_record
from aquakin.study.simulate import simulate_index_inputs
from aquakin.study.study import (
    _REQUIRED,
    _check_kind,
    _flowsheet,
    _folder,
    _index_inputs,
    _Study,
    check_study,
    load_study,
)
from aquakin.utils.result_files import (
    read_matrix,
    read_named_values,
    read_table,
    write_text_atomic,
)
from aquakin.utils.yaml_text import dump_yaml, load_yaml

__all__ = [
    "UNREADABLE",
    "create_study",
    "list_studies",
    "plant_choices",
    "read_study",
    "simulation_study",
    "study_form",
    "study_results",
    "update_study",
]

_KINDS = {
    "simulate": (
        "Simulation",
        "A steady state, or a dynamic run, with chosen streams and measured channels saved.",
        KIND_FIELDS["simulate"],
    ),
    "fisher": (
        "Fisher information",
        "How much a sensor design tells about chosen parameters.",
        KIND_FIELDS["fisher"],
    ),
    "calibrate": (
        "Calibration",
        "Fit chosen parameters to observations in a data table.",
        KIND_FIELDS["calibrate"],
    ),
    "profile": (
        "Profile likelihood",
        "Fit the other parameters at each value of one, to see how well the data fix it.",
        KIND_FIELDS["profile"],
    ),
    "posterior": (
        "Posterior sampling",
        "Draw from the posterior of a calibration by Markov chain Monte Carlo, to see "
        "the full uncertainty of the fitted parameters.",
        KIND_FIELDS["posterior"],
    ),
    "rank": (
        "Sensor ranking",
        "Rank candidate sensor sets by the information they give.",
        KIND_FIELDS["rank"],
    ),
    "evaluate": (
        "Evaluation",
        "Judge a simulation's plant: its effluent against limits, its energy, sludge, "
        "cost and carbon.",
        KIND_FIELDS["evaluate"],
    ),
    "scenarios": (
        "Scenarios",
        "Run the flowsheet under several named sets of parameter values, or over a "
        "sweep of one or two parameters, each run saved and evaluated like a "
        "simulation, and compare them in one table.",
        KIND_FIELDS["scenarios"],
    ),
    # A batch reactor's experiments only: no fields of a flowsheet study.
    "design": (
        "Experiment design",
        "Optimize a batch reactor's sampling times and initial concentrations for the "
        "information they give about chosen parameters.",
        KIND_FIELDS["design"],
    ),
}

#: The kinds that run on no flowsheet: a posterior on its calibrate study's
#: plant or reactor, an evaluation on its simulation's plant, a design on a
#: batch reactor.
_NO_FLOWSHEET = ("posterior", "evaluate", "design")

# (type, label, help, default). Types: text, number, integer, boolean, choice
# (with choices), span (two numbers), times (an even grid or a list of times),
# run_time (a span, output times and their unit), numbers (one number or one per
# channel), parameter / parameters (plant parameter names), parameter_values
# (name -> number), transforms (name -> choice), streams, observables (list of
# {stream, channels}), candidates / candidate (named sensor sets), file, initial_state,
# reactor ({model, conditions, integrator}), experiments (list of {data, initial,
# t_obs}), species (species names), bounds (species -> [low, high]), channels
# (channel names of the effluent), limits (list of {stream, channel, max, basis,
# period, q, allowed}), prices (name -> value, the names the field's choices),
# scenarios (name -> {parameter: value}), sweep (parameter -> values or a grid),
# influents (influent unit -> a table file).
# The defaults an evaluate study's settings keep when left empty.
_EVALUATION_DEFAULTS = EvaluationSettings()

_FIELDS = {
    "description": ("text", "Description", "What the study is for.", None),
    "reactor": (
        "reactor",
        "Reactor",
        "A batch reactor to study in place of the flowsheet: its model (a model file, "
        "or a shipped model's name), its conditions by name, and optionally a published "
        "parameter set to load the model with (parameter_set) and its integrator settings (rtol, atol, order, dtmax, max_steps, reuse_jacobian).",
        None,
    ),
    "experiments": (
        "experiments",
        "Experiments",
        "The reactor's batch experiments: each its initial concentrations by species "
        "(the model's defaults for the others) and, for a fit, a CSV table with a t "
        "column and one column per observed species, copied into the study; for a "
        "Fisher information or a design, its sampling times t_obs when they are not "
        "the study's.",
        [],
    ),
    "base_experiments": (
        "experiments",
        "Experiments already run",
        "Experiments whose information a design counts but does not change, each its "
        "initial concentrations and sampling times.",
        [],
    ),
    "observed": (
        "species",
        "Observed species",
        "The species measured in the reactor's experiments.",
        [],
    ),
    "parameters": (
        "parameter_values",
        "Parameters",
        "Plant parameters set to other values than the flowsheet's for this study (for "
        "a fit, its starting point).",
        {},
    ),
    "influents": (
        "influents",
        "Influent tables",
        "Feed an influent of the flowsheet from a table of the study's own in place of "
        "the feed the flowsheet gives it: a CSV table with t and Q columns, optionally "
        "T, and the model's species. It is copied into the study.",
        {},
    ),
    "initial_state": (
        "initial_state",
        "Initial state",
        "Where the run starts: each unit's own default state, the steady state at the "
        "parameters, or a state saved in a file (a final_state.yaml of another study).",
        "default",
    ),
    "scenarios": (
        "scenarios",
        "Scenarios",
        "Named runs, each a set of plant parameters and their values for that run, on "
        "top of the study's parameters, and optionally its own influent tables "
        "(influents), which replace the study's for the units they name.",
        {},
    ),
    "sweep": (
        "sweep",
        "Sweep",
        "In place of scenarios: one or two plant parameters, each over a list of values "
        "or an even grid; with two, every pair of their values is run.",
        {},
    ),
    "time": (
        "run_time",
        "Run",
        "Leave empty for the steady state; give a time span for a dynamic run, with the "
        "times to save.",
        None,
    ),
    "integrator": (
        "named_values",
        "Integrator",
        "The tolerances and step settings of the study's time integration; each left "
        "out keeps the default. rtol and atol are the tolerances, order the integrator's "
        "(3 or 5), factormax the largest step growth, dtmax the largest step (not in a "
        "fit or a reverse sensitivity), max_steps the step budget (raise it for a long run) "
        "and adjoint_max_steps the step buffer of a fit's gradient. A forward sensitivity "
        "takes rtol, atol, factormax, dtmax and max_steps. colored_jacobian (auto, true or "
        "false) chooses whether the implicit solver's Jacobian is built by graph colouring. "
        "reuse_jacobian (true or false) keeps it over several steps, which makes a long run "
        "faster; at a loose rtol such as 1e-4 the average error can double. Not for a "
        "steady state.",
        None,
    ),
    "streams": (
        "streams",
        "Streams saved",
        "Streams saved whole: flow, temperature and every species.",
        [],
    ),
    "states": (
        "unit_set",
        "Unit states saved",
        "In a run in time, the units whose state is saved over time, one table each: "
        "all of them, none, or those chosen.",
        "all",
    ),
    "boundaries": (
        "boolean",
        "Save the plant's inlets and outlets",
        "Also save the influents that enter the plant and the streams that leave it, "
        "whole, beside the streams named (influents in a run in time).",
        True,
    ),
    "observables": (
        "observables",
        "Measured channels",
        "What is measured, and on which stream: species, or a measurement such as COD, "
        "TKN, NOx, TN, TP, TSS, flow (Q) or temperature (T). A channel of your own is "
        "written as a weighted sum, 'BOD5 = 0.65*[SS] + 0.65*[XS]', with species in "
        "brackets and the measurements above named as they are.",
        [],
    ),
    "free": (
        "parameters",
        "Free parameters",
        "The parameters to estimate.",
        [],
    ),
    "t_obs": (
        "times",
        "Sampling times",
        "When the channels are measured.",
        None,
    ),
    "t_span": (
        "span",
        "Time span",
        "The span the plant is run over (by default, from 0 to the last sampling time).",
        None,
    ),
    "sigma": (
        "numbers",
        "Measurement error",
        "The standard deviation of each channel's measurements: one number for all, or "
        "one per channel, each in the unit of its data column (the one its header states, "
        "else the channel's own). Without data, it is in the channel's own unit.",
        None,
    ),
    "relative_sigma": (
        "boolean",
        "Relative error",
        "Read the measurement error as a fraction of each value.",
        False,
    ),
    "sigma_floor": (
        "number",
        "Smallest error",
        "With a relative error, the smallest standard deviation used.",
        0.0,
    ),
    "sensitivity": (
        "choice",
        "Sensitivity",
        "How the sensitivity of the channels is computed: forward (a variational solve) "
        "or reverse (through the solve the calibration differentiates).",
        "forward",
    ),
    "time_unit": (
        "text",
        "Time unit",
        "The unit of the times given here (by default, the plant's).",
        None,
    ),
    "data": (
        "file",
        "Observations",
        "A CSV table with a t column and one <stream>.<channel> column per measured "
        "channel. It is copied into the study.",
        None,
    ),
    "estimate_sigma": (
        "boolean",
        "Estimate the error",
        "Estimate each channel's measurement error from the fit instead of giving it.",
        False,
    ),
    "transforms": (
        "transforms",
        "Transforms",
        "Fit a parameter in log space (positive_log, for a positive one) or logit space "
        "(for a fraction between 0 and 1).",
        {},
    ),
    "use_priors": (
        "boolean",
        "Use the models' priors",
        "Add the literature priors the models declare on their parameters.",
        False,
    ),
    "n_starts": ("integer", "Starts", "Optimizer starts (the first from the start point).", 1),
    "max_iter": ("integer", "Iterations", "Most optimizer iterations per start.", 500),
    "laplace": (
        "boolean",
        "Uncertainty",
        "Estimate each fitted parameter's uncertainty (a Laplace approximation).",
        False,
    ),
    "profile": (
        "parameter",
        "Profiled parameter",
        "The parameter fixed at each grid value while the others are fitted.",
        None,
    ),
    "grid": ("times", "Grid", "The values of the profiled parameter.", None),
    "delta": (
        "number",
        "Threshold",
        "How far the loss may rise from its best within the confidence interval. Leave it "
        "empty for a 95 % interval.",
        None,
    ),
    "candidates": (
        "candidates",
        "Candidates",
        "The sensor sets to rank, each named, with its channels and measurement error "
        "(in each channel's own unit). "
        "A channel of your own is written as a weighted sum, "
        "'BOD5 = 0.65*[SS] + 0.65*[XS]'.",
        [],
    ),
    "base": (
        "candidate",
        "Sensors in place",
        "Sensors already installed; each candidate is scored as an addition to them.",
        None,
    ),
    "fit": (
        "text",
        "Calibration",
        "The calibrate study whose fit is sampled, by its name in this project. Its "
        "results must be fresh; the samples go stale when it is run again.",
        None,
    ),
    "simulation": (
        "text",
        "Simulation",
        "The simulate study whose results are evaluated, by its name in this project. "
        "Its results must be fresh, and in time it must save every unit's state "
        "(states: all); the evaluation goes stale when it is run again.",
        None,
    ),
    "window": (
        "span",
        "Window",
        "The part of the simulation evaluated, in its time unit, to leave out the "
        "start-up (all of it when empty; a steady state takes none).",
        None,
    ),
    "channels": (
        "channels",
        "Effluent channels",
        "The effluent channels averaged: measurements (TN, TSS, ...), species, BOD or "
        "sums of your own. Empty: COD, BOD, TSS, TKN, NOx, TN and TP, those the model "
        "gives.",
        [],
    ),
    "limits": (
        "limits",
        "Limits",
        "Each limit on a stream's channel, with the statistic the permit states: mean "
        "(flow-weighted, over each period), max (the largest period mean or value), "
        "percentile (q), time_above (the fraction of time over the limit, at most "
        "allowed) or load (kg per day, over each period). A period is in the "
        "simulation's time unit, counted from the window's start.",
        [],
    ),
    "indices": (
        "boolean",
        "Benchmark indices",
        "Also report the benchmark EQI and OCI (updated BSM weights), which compare only "
        "plants scored the same way.",
        False,
    ),
    "costs": (
        "prices",
        "Prices",
        "With them the operating cost is reported: energy (per kWh), carbon dose (per "
        "kg COD), sludge disposal (per kg TSS), biogas (per kg CH4), the carbon charge "
        "(per kg CO2e) and the annual capital cost, in the currency named. A price not "
        "given is a representative figure in USD; the results mark each one.",
        None,
    ),
    "grid_factor": (
        "number",
        "Grid carbon intensity",
        "kg CO2e per kWh; with it the carbon footprint of the energy and of the N2O the "
        "tanks strip is reported.",
        None,
    ),
    "aeration_system": (
        "named_values",
        "Aeration system",
        "A diffuser and blower design; with it the aeration energy is the blowers' and "
        "the air flow is reported. The diffuser depth (m) is required; the standard "
        "transfer efficiency (sote, a fraction, or sote_per_meter), fouling_F, the "
        "standard DO saturation (g O2/m3), o2_per_air (kg O2/m3 of air), the blower "
        "efficiency, the head loss and atmospheric pressure (kPa) and gamma keep their "
        "defaults when not given. Empty: the benchmark aeration energy.",
        None,
    ),
    "do_saturation": (
        "number",
        "DO saturation",
        "The dissolved-oxygen saturation of the benchmark aeration energy (g O2/m3). "
        f"Empty: {_EVALUATION_DEFAULTS.do_saturation:g}.",
        None,
    ),
    "digester_feed_T_C": (
        "number",
        "Digester feed temperature",
        "The digester feed's temperature (°C) for its heating, used when the plant's "
        f"streams carry none. Empty: {_EVALUATION_DEFAULTS.digester_feed_T_C:g}.",
        None,
    ),
    "digester_T_C": (
        "number",
        "Digester temperature",
        "The temperature every digester is heated to (°C). Empty: each digester's own.",
        None,
    ),
    "n_chains": ("integer", "Chains", "Independent chains (at least 2, for R-hat).", 4),
    "n_draws": ("integer", "Draws", "Draws kept per chain, after the warm-up.", 1000),
    "n_warmup": (
        "integer",
        "Warm-up",
        "Steps per chain discarded while the proposal adapts.",
        500,
    ),
    "seed": ("integer", "Seed", "The same seed gives the same draws.", 0),
    "prior_space": (
        "choice",
        "Prior space",
        "transformed: the prior is flat in the coordinates the fit ran in (log k for "
        "a log-transformed rate), the density the fit and its uncertainty describe; "
        "physical: flat in the parameter's own value.",
        "transformed",
    ),
    "criterion": (
        "choice",
        "Criterion",
        "D (overall information), A (average variance), E (worst direction) or "
        "modified_E (conditioning).",
        "D",
    ),
    "subset": (
        "parameters",
        "Scored parameters",
        "The parameters the criterion scores; the other free ones are estimated too but "
        "not scored. Empty scores them all.",
        [],
    ),
    "optimize_times": ("boolean", "Optimize the times", "Move the sampling times.", True),
    "time_bounds": (
        "span",
        "Time window",
        "Where the sampling times may go, in the study's time unit (by default, from 0 "
        "to the latest starting time).",
        None,
    ),
    "min_spacing": (
        "number",
        "Minimum spacing",
        "The least time between two samples of an experiment, in the study's time unit.",
        0.0,
    ),
    "initial_bounds": (
        "bounds",
        "Initial concentrations",
        "The initial concentrations to optimize, each species with its range [low, high]; "
        "every experiment's starting value must lie in it.",
        {},
    ),
}

#: What each choice of a field stands at when it is not given, and in what unit, for a
#: front end to show beside it.
_HINTS = {
    "costs": {
        name: f"per {per.replace('_', ' ')}; {value:g} if not given"
        for name, (value, per) in default_prices().items()
    }
}

_CHOICES = {
    "sensitivity": ["forward", "reverse"],
    "prior_space": ["transformed", "physical"],
    "criterion": ["D", "A", "E", "modified_E"],
    "transforms": ["none", "positive_log", "logit"],
    "initial_state": ["default", "steady"],
    "limits": list(BASES),
    "costs": list(_Costs.model_fields),
    "aeration_system": list(_AerationSystem.model_fields),
    "integrator": list(PlantIntegrator.model_fields),
}


def study_form() -> dict:
    """Every setting of a study, and which kinds use which, as plain data.

    Returns
    -------
    dict
        ``{"kinds": [{"kind", "label", "summary", "fields", "required",
        "reactor_fields", "reactor_required", "flowsheet"}], "fields": {name:
        {"type", "label", "help", "default", "choices", "hints"}}}``. ``hints``
        says of a choice what it is when not given, with its unit (the prices'
        only). ``fields`` of a
        kind are those of a study of the flowsheet, in the order a form shows
        them; ``reactor_fields`` those of a study of a batch reactor (empty for
        a kind that takes no reactor); ``flowsheet`` whether a study of the
        kind runs on a flowsheet it names (``false`` for a posterior study,
        which runs on its calibrate study's, and a design, which runs on a batch
        reactor), so a front end sends the spec it has open only to a kind that
        takes one, and offers a kind with no ``fields`` only for a reactor.
    """

    kinds = [
        {
            "kind": kind,
            "label": label,
            "summary": summary,
            "fields": list(fields),
            "required": list(_REQUIRED.get(kind, ())),
            "reactor_fields": list(REACTOR_KIND_FIELDS.get(kind, ())),
            "reactor_required": list(REACTOR_REQUIRED.get(kind, ())),
            "flowsheet": kind not in _NO_FLOWSHEET,
        }
        for kind, (label, summary, fields) in _KINDS.items()
    ]
    fields = {
        name: {
            "type": kind,
            "label": label,
            "help": help_text,
            "default": default,
            "choices": _CHOICES.get(name, []),
            "hints": _HINTS.get(name, {}),
        }
        for name, (kind, label, help_text, default) in _FIELDS.items()
    }
    return {"kinds": kinds, "fields": fields}


def plant_choices(spec, *, base_dir=None) -> dict:
    """What a study of the flowsheet ``spec`` may name.

    Parameters
    ----------
    spec : dict or str or pathlib.Path
        The flowsheet, or its file.
    base_dir : str or pathlib.Path, optional
        Where a mapping's relative paths point from.

    Returns
    -------
    dict
        ``{"streams": [...], "parameters": [...], "channels": {stream: [...]},
        "units": [...], "influents": [...]}``: the named streams then every
        ``unit.port`` output (a zoned tank's own last), the plant's parameter
        names, per stream the measurements its model gives then its species
        (temperature only when an influent carries one), the units with a state
        (those a simulation may save over time), and the influents (those a
        study may feed from a table).
    """
    from aquakin.plant import Plant

    plant = Plant.from_spec(spec, base_dir=base_dir)
    streams = stream_names(plant)
    measures = _measures(plant, streams)
    channels = {s: [*measures[s], *model_of(plant, s).species] for s in streams}
    return {
        "streams": streams,
        "parameters": plant.parameter_names(),
        "channels": channels,
        "units": list(state_positions(plant)),
        "influents": list(plant.influents),
    }


def _measures(plant, streams: list[str]) -> dict[str, list[str]]:
    """The measurement keywords the model of each of ``streams`` gives
    (temperature only when an influent carries one), by stream.

    Which keywords a model gives depends on the model alone, and reading them
    parses every species' unit, so each model is asked once however many
    streams carry it (every stream of BSM1 carries one model).
    """
    warm = any(series.T is not None for series in plant.influents.values())
    by_model: dict[int, list[str]] = {}
    out = {}
    for stream in streams:
        model = model_of(plant, stream)
        if id(model) not in by_model:
            by_model[id(model)] = _model_measures(model, warm)
        out[stream] = list(by_model[id(model)])
    return out


def _model_measures(model, warm: bool) -> list[str]:
    """The measurement keywords ``model`` gives, ``T`` only when ``warm``."""
    from aquakin.plant.measures import KEYWORDS, measure_map

    given = []
    for keyword in KEYWORDS:
        if keyword == "T" and not warm:
            continue
        try:
            measure_map(model, (keyword,))
        except (KeyError, ValueError):
            continue
        given.append(keyword)
    return given


def simulation_study(spec, *, base_dir=None) -> dict:
    """The settings of a plain simulation of the flowsheet ``spec``.

    The plant at steady state, saving every stream that leaves it (an output
    port nothing is connected to, by its stream name when it has one) and the
    measurements its model gives on each (flow, COD, TKN, TN, TSS, ...).

    Parameters
    ----------
    spec : dict or str or pathlib.Path
        The flowsheet, or its file.
    base_dir : str or pathlib.Path, optional
        Where a mapping's relative paths point from.

    Returns
    -------
    dict
        Study settings for :func:`create_study`.

    Raises
    ------
    StudyError
        If no stream leaves the plant and none is named.
    """
    from aquakin.plant import Plant

    plant = Plant.from_spec(spec, base_dir=base_dir)
    streams = plant_outlets(plant)
    if not streams:
        streams = list(plant.list_streams())
    if not streams:
        raise StudyError("no stream leaves the plant: connect an outlet or name a stream")
    # Every model gives at least the flow, so each stream has a measurement.
    measures = _measures(plant, streams)
    return {
        "kind": "simulate",
        "description": "The plant at steady state: the streams that leave it.",
        "streams": streams,
        "observables": [{"stream": s, "channels": measures[s]} for s in streams],
    }


#: The state of a listed study whose ``study.yaml`` cannot be read (beside
#: :data:`aquakin.study.study.STATES`, which a readable study is in).
UNREADABLE = "unreadable"


def list_studies(project) -> list[dict]:
    """Every study of a project with where it stands, for a front end to list.

    Parameters
    ----------
    project : str or pathlib.Path
        The project folder (the one holding ``studies/``).

    Returns
    -------
    list of dict
        One entry per ``studies/<name>/study.yaml``, sorted by name:
        ``"name"``, ``"path"`` (the study folder), ``"kind"``,
        ``"description"``, ``"state"`` (one of
        :data:`~aquakin.study.study.STATES`, or :data:`UNREADABLE` when the
        study cannot be read), ``"has_results"``, ``"frozen"``,
        ``"flowsheet"`` (the spec its plant is built from: the snapshot's for a
        frozen study; ``None`` for a reactor, posterior or evaluate study, or when
        unreadable),
        ``"reactor"`` (a reactor study's model, else ``None``), ``"running"``
        (the run in progress, from whichever program, as
        :class:`~aquakin.study.StudyStatus` gives it, else ``None``),
        ``"reasons"``, ``"notes"`` and ``"warnings"`` (what the run warned
        about, ``None`` when that was not recorded).
        An unreadable study's ``reasons`` holds why.
    """
    from aquakin.plant.errors import error_reply

    out = []
    folder = Path(project) / STUDIES_DIR
    for path in sorted(folder.glob(f"*/{STUDY_FILE}")) if folder.is_dir() else []:
        entry = {"name": path.parent.name, "path": str(path.parent)}
        try:
            spec = load_study(path.parent)
            status = check_study(path.parent)
            entry |= {
                "kind": spec.kind,
                "description": spec.description or "",
                "state": status.state,
                "has_results": status.has_results,
                "frozen": status.frozen,
                "flowsheet": None
                if spec.reactor is not None or spec.kind in _NO_FLOWSHEET
                else str(_flowsheet(path.parent, spec)),
                "reactor": None if spec.reactor is None else spec.reactor.model,
                "running": status.running,
                "reasons": status.reasons,
                "notes": status.notes,
                "warnings": status.warnings,
            }
        except Exception as exc:  # one broken study is listed as such, not the listing lost
            entry |= {
                "kind": "",
                "description": "",
                "state": UNREADABLE,
                "has_results": False,
                "frozen": False,
                "flowsheet": None,
                "reactor": None,
                "running": None,
                "reasons": [error_reply(exc)["error"]],
                "notes": [],
                "warnings": None,
            }
        out.append(entry)
    return out


def study_results(path) -> dict:
    """A study's results as plain data, for a front end to show: everything but
    the series.

    The values with a time or draw axis (a simulation in time, a calibration's
    fitted curves and its data, a posterior's draws) can be far larger than a
    reply should be, so they are left to :func:`~aquakin.study.read_results`,
    which reads the slice asked for; ``"index"`` says what each table holds.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.

    Returns
    -------
    dict
        ``{"kind", "files"}`` (the result file names), the study's standing as
        :func:`~aquakin.study.check_study` gives it (``"state"``,
        ``"has_results"``, ``"reasons"``, ``"notes"``, ``"warnings"``), ``"index"`` (the
        results index: each table's columns, rows, time range and units), and
        what its kind's reader finds (``_READERS``). A ``simulate`` study gives
        ``"steady"``, and at a steady state ``"units"`` and per stream its
        values by channel: ``"streams"`` (flow, species, temperature) and
        ``"measured"`` (the observables' channels), each ``{stream: {channel:
        value}}``. Temperature is in °C (the files keep the plant's kelvin).
        Fisher, rank, calibrate and profile studies give their summaries,
        tables and matrices; a posterior its summary and a histogram of each
        parameter's draws; an evaluation its figures (``"evaluation"``) and its
        compliance table (``"table"``, one row per limit). A value that is not
        finite is ``None``.

    Raises
    ------
    StudyError
        If the study has no results.
    """
    folder = _folder(path)
    study = load_study(folder)
    out = folder / RESULTS
    if not out.is_dir():
        raise StudyError(f"study {folder.name} has no results; run it first")
    status = check_study(folder)
    result: dict = {
        "kind": study.kind,
        "files": sorted(p.name for p in out.iterdir()),
        "state": status.state,
        "has_results": status.has_results,
        "reasons": status.reasons,
        "notes": status.notes,
        "warnings": status.warnings,
        "index": read_index(out, lambda: _index_inputs(folder, study)),
    }
    result.update(_reader(study.kind)(folder, study, out))
    return result


def _reader(kind: str):
    """The function that reads a ``kind`` study's results (``_READERS``)."""
    try:
        return _READERS[kind]
    except KeyError:
        raise StudyError(f"no result reader for a {kind!r} study") from None


def _yaml_file(path: Path):
    return _finite_tree(load_yaml(path.read_text(encoding="utf-8"))) if path.is_file() else None


def _read_simulate(folder: Path, study, out: Path) -> dict:
    """A steady state's streams and measured channels, by stream, with their
    units; a run in time gives only ``steady`` (its series are read with
    :func:`~aquakin.study.read_results`)."""
    found: dict = {"steady": study.time is None}
    if study.time is not None:
        return found
    streams = [*study.streams, *(o.stream for o in study.observables)]
    found["units"] = stream_units(_flowsheet(folder, study), list(dict.fromkeys(streams)))[0]
    for key, name in (("streams", STREAMS_STEADY_FILE), ("measured", MEASURED_STEADY_FILE)):
        file = out / name
        if file.is_file():
            found[key] = finite(read_named_values(file))
            for channels in found[key].values():
                if "T" in channels:
                    channels["T"] = _celsius(channels["T"])
    return found


def _read_fisher(folder: Path, study, out: Path) -> dict:
    """The Fisher summary (values, standard deviations, criteria) and its matrix."""
    found: dict = {"summary": _yaml_file(out / FISHER_SUMMARY_FILE)}
    if (out / FISHER_FILE).is_file():
        matrix, rows, _ = read_matrix(out / FISHER_FILE)
        found["matrix"] = {"names": rows, "rows": finite(matrix.tolist())}
    return found


def _read_rank(folder: Path, study, out: Path) -> dict:
    """The ranking table and the criterion it was ranked by."""
    found: dict = {"criterion": study.criterion}
    if (out / RANKING_FILE).is_file():
        found["table"] = _finite_tree(read_table(out / RANKING_FILE))
    return found


def _read_calibrate(folder: Path, study, out: Path) -> dict:
    """The fit's summary, with ``std_status`` saying why when a parameter has no
    finite standard deviation; the fitted channels and the observations are the
    tables ``fitted`` and ``data`` of :func:`~aquakin.study.read_results`."""
    path = out / FIT_FILE
    if not path.is_file():
        return {"summary": None}
    raw = load_yaml(path.read_text(encoding="utf-8"))
    # An infinite or absent standard deviation has no JSON number: say what it was.
    std = raw.get("std") or {}
    status = {n: _std_status(v) for n, v in std.items() if not math.isfinite(v)}
    summary = {k: _finite_tree(v) for k, v in raw.items()}
    return {"summary": summary | ({"std_status": status} if status else {})}


def _std_status(std: float) -> str:
    """Why a fitted parameter has no finite standard deviation."""
    return "on a bound" if math.isnan(std) else "not determined"


def _read_profile(folder: Path, study, out: Path) -> dict:
    """The profile's summary (best value, interval) and its table."""
    found: dict = {"summary": _yaml_file(out / PROFILE_SUMMARY_FILE)}
    if (out / PROFILE_FILE).is_file():
        found["table"] = _finite_tree(read_table(out / PROFILE_FILE))
    return found


#: Bins of each parameter's histogram of draws (:func:`_read_posterior`).
HISTOGRAM_BINS = 30


def _read_posterior(folder: Path, study, out: Path) -> dict:
    """The posterior's summary (each parameter's optimum, mean, standard
    deviation, quantiles, R-hat and effective sample size, and the chains'
    acceptance rates), and each parameter's histogram of draws: ``{parameter:
    {"edges": [...], "counts": [...]}}`` over :data:`HISTOGRAM_BINS` bins."""
    import numpy as np

    found: dict = {"summary": _yaml_file(out / POSTERIOR_FILE)}
    if (out / DRAWS_FILE).is_file():
        table = read_table(out / DRAWS_FILE)
        histograms = {}
        for name, values in table.items():
            if name in ("chain", "draw"):
                continue
            counts, edges = np.histogram(np.asarray(values, dtype=float), HISTOGRAM_BINS)
            histograms[name] = {"edges": finite(edges.tolist()), "counts": counts.tolist()}
        found["histograms"] = histograms
    return found


def _read_design(folder: Path, study, out: Path) -> dict:
    """The design: the optimized experiments, the criterion at the start and at
    the optimum, and the standard deviations at both."""
    return {"summary": _yaml_file(out / DESIGN_FILE)}


def _read_evaluate(folder: Path, study, out: Path) -> dict:
    """The evaluation (every figure with its unit, the notes, whether every
    limit was met) and its compliance table, one row per limit."""
    found: dict = {"evaluation": _yaml_file(out / EVALUATION_FILE)}
    if (out / COMPLIANCE_FILE).is_file():
        found["table"] = _finite_tree(read_table(out / COMPLIANCE_FILE))
    return found


def _read_scenarios(folder: Path, study, out: Path) -> dict:
    """Each run's overrides, outcome and error (``"scenarios"``, in the study's
    order), the comparison table by scenario (``"comparison"``) and its
    figures' units (``"units"``); then, for a steady state, each finished run's
    streams and measured channels as a simulation's are read (``"runs"``), and
    for a run in time the index of a finished run (``"run_index"``: the tables
    every run saved)."""
    record = scenario_record(out)
    comparison, units = scenario_comparison(out)
    found: dict = {
        "steady": study.time is None,
        "scenarios": record,
        "comparison": _finite_tree(comparison),
        "units": units,
    }
    finished = [name for name, run in record.items() if run.get("outcome") == "finished"]
    if finished:
        # The study's prices, the same for every run.
        first: Any = _yaml_file(out / SCENARIOS_DIR / finished[0] / EVALUATION_FILE) or {}
        found["prices"] = (first.get("cost") or {}).get("prices") or {}
    if study.time is None:
        found["runs"] = {
            name: _read_simulate(folder, study, out / SCENARIOS_DIR / name) for name in finished
        }
    elif finished:
        # Every run saves the same tables, so one run's index says what a
        # front end can chart across them all.
        found["run_index"] = read_index(
            out / SCENARIOS_DIR / finished[0],
            lambda: simulate_index_inputs(_flowsheet(folder, study), study),
        )
    return found


#: Each kind's result reader, ``(folder, study, results folder) -> dict``; one per
#: entry of :data:`~aquakin.study.study.KINDS`, like ``_RUNNERS``.
_READERS = {
    "simulate": _read_simulate,
    "fisher": _read_fisher,
    "calibrate": _read_calibrate,
    "profile": _read_profile,
    "rank": _read_rank,
    "posterior": _read_posterior,
    "design": _read_design,
    "evaluate": _read_evaluate,
    "scenarios": _read_scenarios,
}


def _finite_tree(value):
    """A YAML or table value with every number finite or ``None`` (text kept)."""
    if isinstance(value, dict):
        return {k: _finite_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite_tree(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _celsius(kelvin):
    if isinstance(kelvin, list):
        return [_celsius(v) for v in kelvin]
    return None if kelvin is None else kelvin - ZERO_CELSIUS


def _bring_in(folder: Path, study: dict, key: str, project: Path) -> None:
    """Copy the file ``study[key]`` names into the study folder, keeping its name."""
    value = study.get(key)
    if not value or (key == "initial_state" and value in ("default", "steady")):
        return
    study[key] = _bring_in_file(folder, value, key, project)


def _bring_in_file(folder: Path, value: str, key: str, project: Path) -> str:
    """Copy the file ``value`` into the study folder, keeping its name, and
    return that name. A relative path is read from the study folder, else the
    project."""
    source = Path(value)
    if not source.is_absolute():
        inside = folder / source
        source = inside if inside.is_file() else project / source
    if not source.is_file():
        raise StudyError(f"{key}: {value} does not exist")
    dest = folder / source.name
    if source.resolve() != dest.resolve():
        if dest.exists() and dest.read_bytes() != source.read_bytes():
            raise StudyError(f"{key}: the study already holds another {source.name}")
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    return source.name


def _reactor_files(folder: Path, study: dict, project: Path) -> None:
    """Copy each experiment's data table into the study, and store a model file
    relative to the study folder (an absolute one, or one relative to the
    project), as a run reads it."""
    from aquakin.plant.spec import _is_file_base

    experiments = []
    for i, experiment in enumerate(study.get("experiments") or []):
        experiment = dict(experiment)
        if experiment.get("data"):
            experiment["data"] = _bring_in_file(
                folder, experiment["data"], f"experiments[{i}].data", project
            )
        experiments.append(experiment)
    if experiments:
        study["experiments"] = experiments
    reactor = study.get("reactor")
    if not reactor or not _is_file_base(reactor.get("model", "")):
        return
    model = Path(reactor["model"])
    if not model.is_absolute():
        if (folder / model).is_file():
            return
        model = project / model
    if not model.is_file():
        raise StudyError(f"reactor.model: {reactor['model']} does not exist")
    try:
        relative = Path(os.path.relpath(model.resolve(), folder.resolve())).as_posix()
    except ValueError:  # another drive (Windows): keep the absolute path
        relative = str(model)
    study["reactor"] = {**reactor, "model": relative}


def _relative_flowsheet(folder: Path, study: dict) -> None:
    """Store an absolute ``flowsheet`` relative to the study folder, and leave it
    out when it is the default, so a front end can name the spec file it has
    open without knowing where studies sit in a project."""
    value = study.get("flowsheet")
    if not value or not Path(value).is_absolute():
        return
    try:
        relative = Path(os.path.relpath(Path(value).resolve(), folder.resolve())).as_posix()
    except ValueError:  # another drive (Windows): keep the absolute path
        return
    if relative == _Study.model_fields["flowsheet"].default:
        del study["flowsheet"]
    else:
        study["flowsheet"] = relative


def _scenario_tables(folder: Path, study: dict, project: Path) -> None:
    """Copy each scenario's own influent tables into the study folder."""
    scenarios = study.get("scenarios")
    if not scenarios:
        return
    copied = {}
    for name, scenario in scenarios.items():
        tables = scenario.get(INFLUENTS)
        if tables:
            scenario = {
                **scenario,
                INFLUENTS: {
                    unit: _bring_in_file(
                        folder, table, f"scenarios.{name}.{INFLUENTS}.{unit}", project
                    )
                    for unit, table in tables.items()
                },
            }
        copied[name] = scenario
    study["scenarios"] = copied


def _write(folder: Path, study: dict, project: Path) -> Path:
    from pydantic import ValidationError

    study = dict(study)
    try:
        checked = _Study.model_validate(study)
    except ValidationError as exc:
        lines = [
            f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
            for err in exc.errors(include_url=False)
        ]
        raise StudyError("the study is not valid:\n  " + "\n  ".join(lines)) from None
    _check_kind(checked, "the study")
    if takes_use_priors(study):
        # Always written, so the file keeps its meaning if the default moves.
        study["use_priors"] = checked.use_priors
    for key in ("data", "initial_state"):
        _bring_in(folder, study, key, project)
    if study.get("influents"):
        study["influents"] = {
            name: _bring_in_file(folder, table, f"influents.{name}", project)
            for name, table in study["influents"].items()
        }
    _scenario_tables(folder, study, project)
    _reactor_files(folder, study, project)
    _relative_flowsheet(folder, study)
    folder.mkdir(parents=True, exist_ok=True)
    text = dump_yaml({"study": study})
    write_text_atomic(folder / STUDY_FILE, text)
    return folder


def create_study(project, name: str, study: dict) -> Path:
    """Write a new study ``project/studies/<name>/`` from plain settings.

    The settings are checked exactly as :func:`~aquakin.study.run_study` reads
    them; a ``data`` table, an ``initial_state`` file or an ``influents`` table
    outside the study folder is copied into it, so the study holds its own inputs.

    Parameters
    ----------
    project : str or pathlib.Path
        The project folder (the one holding ``flowsheet.yaml``).
    name : str
        The study's folder name (letters, digits, ``_`` and ``-``).
    study : dict
        The ``study:`` settings (see :func:`study_form`). A relative file path
        is read from the project folder. An absolute ``flowsheet`` is stored
        relative to the study folder (and left out when it is the project's
        ``flowsheet.yaml``).

    Returns
    -------
    pathlib.Path
        The study folder.

    Raises
    ------
    StudyError
        If the name is taken or not a valid name, the settings are not a study,
        or a file it names does not exist.
    """
    from aquakin.plant.errors import NAME_PATTERN

    project = Path(project)
    if not NAME_PATTERN.match(name):
        raise StudyError(
            f"study name {name!r} must start with a letter or '_' and hold only letters, "
            f"digits, '_' and '-'"
        )
    folder = project / STUDIES_DIR / name
    if folder.exists():
        raise StudyError(f"a study named {name} already exists")
    try:
        return _write(folder, study, project)
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise


def update_study(path, study: dict) -> Path:
    """Replace a study's settings (its ``study.yaml``); results already there stay.

    A changed setting makes the results stale (see
    :func:`~aquakin.study.check_study`), so the study shows that it needs to
    run again.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    study : dict
        The new ``study:`` settings; an absolute ``flowsheet`` is stored as for
        :func:`create_study`.

    Returns
    -------
    pathlib.Path
        The study folder.
    """
    folder = _folder(path)
    load_study(folder)  # it is a study
    refuse_while_running(folder, "edit")
    return _write(folder, study, folder.parent.parent)


def read_study(path) -> dict:
    """A study's settings as plain data, defaults left out (for a form to edit).

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.

    Returns
    -------
    dict
    """
    study = load_study(path)
    return {"kind": study.kind, **study.model_dump(mode="json", exclude_defaults=True)}
