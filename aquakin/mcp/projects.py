"""Tools that change a project: write a flowsheet, and create, edit and run studies.

Each calls the function the editor's ``aquakin serve`` worker calls
(:func:`~aquakin.plant.spec.write_spec`, :mod:`aquakin.study`), so a flowsheet
or study the assistant writes is the file the editor would have written, and
the editor shows it. The refusals of those functions stand: a study with
results is not run again without ``replace``, and a frozen study is not
unfrozen without ``discard_results``. Writing a flowsheet over an existing file
also needs ``replace``.
"""

from __future__ import annotations

from pathlib import Path

from aquakin.mcp.runs import start_run


def write_flowsheet(
    path: str, spec: dict, base_dir: str | None = None, replace: bool = False
) -> dict:
    """Write a plant flowsheet file, checking every unit's settings first.

    The file the editor saves: settings filled in from the catalogue
    defaults, models and data tables from outside the folder copied in, the
    file replaced atomically. A spec that does not check out writes nothing.
    An editor with the file open shows the new version.

    Parameters
    ----------
    path : str
        The flowsheet file to write (``.yaml``, or ``.json``).
    spec : dict
        The flowsheet: units, connections and settings, as ``read_flowsheet``
        returns it.
    base_dir : str, optional
        The folder relative paths in ``spec`` are relative to (default: the
        folder of ``path``).
    replace : bool, optional
        Write over an existing file. Without it an existing file is refused.

    Returns
    -------
    dict
        The flowsheet as written.
    """
    from aquakin.plant.spec import write_spec

    if Path(path).exists() and not replace:
        raise FileExistsError(
            f"{path} already exists; read it with read_flowsheet, then write it again "
            f"with replace=true to overwrite it"
        )
    return write_spec(spec, path, base_dir=base_dir)


def list_studies(project: str) -> list[dict]:
    """List a project's studies with where each stands (fresh, stale, not run, ...).

    Parameters
    ----------
    project : str
        The project folder: the one holding the flowsheet and ``studies/``.

    Returns
    -------
    list of dict
        Per study: ``name``, ``path`` (its folder, what the other study tools
        take), ``kind``, ``description``, ``state``, ``has_results``,
        ``frozen``, ``flowsheet``, ``reactor``, ``running`` (the run in
        progress, or ``None``), ``reasons`` and ``notes``.
    """
    from aquakin.study import list_studies as listed

    return listed(project)


def study_settings() -> dict:
    """Describe every kind of study (simulate, fisher, calibrate, profile, rank,
    posterior, design, evaluate, scenarios) and every setting a study can have:
    its type, default, help, which kinds use it and which are required
    (``reactor_fields`` for a study of a batch reactor, the only kind of design
    study); and the templates a new project can start from (``new_project``).

    Returns
    -------
    dict
        ``kinds`` (each with its ``fields`` and ``required``), ``fields``
        (each setting) and ``templates``.
    """
    from aquakin.study import project_templates, study_form

    return {**study_form(), "templates": project_templates()}


def new_project(folder: str, template: str) -> dict:
    """Start a project from a template, a worked plant that runs at once: its
    flowsheet, the model files it reads and its studies, none run. Change it
    into the user's own plant from there. study_settings lists the templates
    (the benchmark plants). Nothing is written over: a folder already holding
    one of the template's files or studies is refused, and nothing is copied.

    Parameters
    ----------
    folder : str
        The project folder, made if it does not exist.
    template : str
        The template's name, as study_settings' ``templates`` list it.

    Returns
    -------
    dict
        The project, its flowsheet file, the files written and the studies'
        folders (for run_study).
    """
    from aquakin.study import new_project as start

    return start(folder, template)


def study_choices(flowsheet: str) -> dict:
    """List what a study of a flowsheet may name: its streams, its parameters
    (as ``"<model>.<parameter>"``), each stream's measured channels, and the
    units with a state (those a simulation's ``states`` may name), and the
    influents (those a study's ``influents`` may feed from a table).

    Parameters
    ----------
    flowsheet : str
        The flowsheet file.

    Returns
    -------
    dict
        ``{"streams": [...], "parameters": [...], "channels": {stream: [...]},
        "units": [...], "influents": [...]}``.
    """
    from aquakin.study import plant_choices

    return plant_choices(flowsheet)


def read_study(path: str) -> dict:
    """Read a study's settings.

    Parameters
    ----------
    path : str
        The study folder (from ``list_studies``).

    Returns
    -------
    dict
        ``{"kind", ...settings}``, as ``create_study`` and ``update_study`` take
        it.
    """
    from aquakin.study import read_study as read

    return read(path)


def create_study(project: str, name: str, study: dict) -> str:
    """Create a study in a project: an analysis of the project's flowsheet, or,
    with a ``reactor:`` block, of a batch reactor and its experiments.

    Parameters
    ----------
    project : str
        The project folder.
    name : str
        The study's name (its folder under ``studies/``); must be new.
    study : dict
        ``{"kind": ..., ...settings}``: the settings ``study_settings`` lists
        for that kind, naming streams, parameters and channels from
        ``study_choices``.

    Returns
    -------
    str
        The new study's folder.
    """
    from aquakin.study import create_study as create

    return str(create(project, name, study))


def update_study(path: str, study: dict) -> str:
    """Replace a study's settings. Its results stay, and show as stale until it
    is run again.

    Parameters
    ----------
    path : str
        The study folder.
    study : dict
        ``{"kind": ..., ...settings}``, the whole of the new settings.

    Returns
    -------
    str
        The study's folder.
    """
    from aquakin.study import update_study as update

    return str(update(path, study))


def run_study(path: str, replace: bool = False) -> dict:
    """Start running a study in the background and return once it has started;
    ask ``study_status`` how it is going. The run is a process of its own: it
    goes on if this conversation or the assistant's app closes, and the editor
    shows its progress and results.

    Parameters
    ----------
    path : str
        The study folder.
    replace : bool, optional
        Replace the results the study has. Without it a study with results is
        refused (copy_study keeps them).

    Returns
    -------
    dict
        The study's status (see ``study_status``).
    """
    from aquakin.study.running import refuse_while_running
    from aquakin.study.study import load_study, refuse_replacing_results

    folder = Path(path)
    refuse_while_running(folder, "run")
    # Refused here, where the assistant sees why, by the run's own check.
    load_study(folder)
    refuse_replacing_results(folder, replace)
    start_run(folder, replace=replace)
    return study_status(path)


def preview_table(path: str, flowsheet: str | None = None) -> dict:
    """Preview a CSV table before a study reads it: its style, rows, time
    range and step, each column's range and missing values, and its first
    rows, as the file has them, with the ``unit`` a column's header states.
    Given the flowsheet, it also says what each column matches (a ``data:``
    column's stream and channel, an influent's columns) and the unit it is
    converted into, or the error a study would give. Use it on a user's file
    before ``create_study``.

    Parameters
    ----------
    path : str
        The CSV file.
    flowsheet : str, optional
        The flowsheet file whose streams and influents the columns are matched to.

    Returns
    -------
    dict
        The table's summary and, with a flowsheet, its matches.
    """
    from aquakin.study import preview_table as preview

    return preview(path, flowsheet)


def estimate_results(path: str) -> dict:
    """Say how large a study's results will be before running it: a simulation
    in time writes a value per saved time for every state and channel it
    saves. Above 200 MB the reply warns and says what to save less of
    (``time.t_eval``, ``states``, ``streams``); tell the user before running.

    Parameters
    ----------
    path : str
        The study folder.

    Returns
    -------
    dict
        ``rows``, ``columns``, ``bytes`` (``None`` when the solver chooses
        the times, or the results are small) and ``warning``.
    """
    from aquakin.study import estimate_results as estimate

    return estimate(path)


def study_status(path: str) -> dict:
    """Say where a study stands and, while a run of it is in progress (started
    here, in the editor or anywhere else), how far it has got.

    Parameters
    ----------
    path : str
        The study folder.

    Returns
    -------
    dict
        ``state`` (that of the results it had before a run in progress),
        ``has_results``, ``reasons``, ``notes``, ``warnings`` (what the run
        warned about: tell the user; ``None``: not recorded) and ``running``:
        ``None``, or the run's start and latest ``progress``.
    """
    from aquakin.study import check_study

    status = check_study(path)
    return {
        "state": status.state,
        "has_results": status.has_results,
        "reasons": status.reasons,
        "notes": status.notes,
        "warnings": status.warnings,
        "running": status.running,
    }


def cancel_study(path: str) -> dict:
    """Stop a study's run at its next checkpoint, whichever program started it.
    Results it had before the run are kept.

    Parameters
    ----------
    path : str
        The study folder.

    Returns
    -------
    dict
        The study's status (see ``study_status``).
    """
    from aquakin.study import cancel_study as cancel

    cancel(path)
    return study_status(path)


def study_results(path: str) -> dict:
    """Read a study's results as data, all but the series: the values of a
    steady state by stream and channel; the summaries, tables and matrices of an
    analysis; and the results ``index``, which says what each table in time
    holds (its columns grouped by stream, rows, time range and units). Read a
    series with ``query_results``.

    Parameters
    ----------
    path : str
        The study folder.

    Returns
    -------
    dict
        ``kind``, ``files``, the study's standing (``state``, ``has_results``,
        ``reasons``, ``notes``, ``warnings``), ``index`` and its kind's results.
    """
    from aquakin.study import study_results as results

    return results(path)


def mass_balance(
    path: str, components: list[str] | None = None, scenario: str | None = None
) -> dict:
    """Check that a simulation study's run conserves mass: per component (COD,
    N, P), what came in, went out, left as gas and accumulated, and the
    imbalance, from the run's saved results with no new solve. The run must
    be in time and have saved every unit's state.

    Parameters
    ----------
    path : str
        The study folder.
    components : list of str, optional
        The components to balance (default COD, N and P).
    scenario : str, optional
        For a scenarios study, the run balanced, by its name in
        study_results' ``scenarios``.

    Returns
    -------
    dict
        Per component the terms, the imbalance and whether it closes, broken
        down by source, outlet and unit to locate an imbalance. The flows are
        integrated over the saved times, so a coarse save grid leaves an
        imbalance of its own.
    """
    from aquakin.study import study_mass_balance

    if components is None:
        return study_mass_balance(path, scenario=scenario)
    return study_mass_balance(path, components, scenario=scenario)


def out_of_date(path) -> str | None:
    """What a reply made from a study's results says when they no longer are
    those of its settings and plant (stale) or were edited (damaged), else
    ``None``."""
    from aquakin.study import check_study

    status = check_study(path)
    if status.state not in ("stale", "damaged"):
        return None
    why = "; ".join(status.reasons)
    return f"The results of study {Path(path).resolve().name} are {status.state}: {why}."


#: The most values ``query_results`` returns unless asked for more: a long run
#: read whole would fill the conversation.
QUERY_LIMIT = 2000


def query_results(
    path: str,
    table: str,
    columns: list[str] | None = None,
    t: list[float] | None = None,
    every: int | None = None,
    stats: bool = False,
    max_values: int = QUERY_LIMIT,
    scenario: str | None = None,
) -> dict:
    """Read part of one results table of a study, as ``study_results``'
    ``index`` lists them. Ask for the columns and time window needed, or for
    statistics, rather than the whole table: a reply over ``max_values``
    values is refused with how to narrow it.

    Parameters
    ----------
    path : str
        The study folder.
    table : str
        A table of the index, or ``"stream:<name>"`` for a stream the run did
        not save, rebuilt from the unit states it saved.
    columns : list of str, optional
        Column names or patterns, ``"<stream>.<channel>"`` (``"effluent.*"``,
        ``"*.SNH"``). Default: every column.
    t : list of float, optional
        ``[start, end]``: only the rows in this time window, in the index's
        ``time_unit``.
    every : int, optional
        Only every ``every``-th row.
    stats : bool, optional
        Each column's statistics (range, means, percentiles, final value)
        and each stream's flow-weighted means and loads instead of the
        values (never refused).
    max_values : int, optional
        The most values to return (default 2000).
    scenario : str, optional
        For a scenarios study run in time, the run read (its tables are those
        of study_results' ``run_index``).

    Returns
    -------
    dict
        The values by column (``None`` where not finite), or the statistics,
        with their units; ``out_of_date`` says so when the results are not
        those of the study as it is now.
    """
    from aquakin.study import read_results

    window = None if t is None else tuple(t)
    reply = read_results(
        path,
        table,
        columns=columns,
        t=window,
        every=every,
        stats=stats,
        max_values=max_values,
        scenario=scenario,
    )
    note = out_of_date(path)
    return reply if note is None else {**reply, "out_of_date": note}


def copy_study(path: str, name: str) -> str:
    """Copy a study, results included, to a new study of the same project.

    Parameters
    ----------
    path : str
        The study folder.
    name : str
        The copy's name; must be new.

    Returns
    -------
    str
        The copy's folder.
    """
    from aquakin.study import copy_study as copy

    return str(copy(path, name))


def rename_study(path: str, name: str) -> str:
    """Rename a study, results included. Refused while it runs, when a study of
    that name exists, or when another study names it as its source (a
    posterior's ``fit``, an evaluation's ``simulation``): change that study
    first.

    Parameters
    ----------
    path : str
        The study folder.
    name : str
        Its new name; must be new.

    Returns
    -------
    str
        The renamed study's folder.
    """
    from aquakin.study import rename_study as rename

    return str(rename(path, name))


def delete_study(path: str, discard_results: bool = False) -> str:
    """Delete a study by moving its folder to the project's ``trash/`` folder,
    from which it can be moved back. Refused while it runs, or when another
    study names it as its source (change that study first).

    Parameters
    ----------
    path : str
        The study folder.
    discard_results : bool, optional
        Agree to delete a study that has results (a frozen one included);
        without it such a study is refused. Ask the user first.

    Returns
    -------
    str
        Where the study now is, under ``trash/``.
    """
    from aquakin.study import delete_study as delete

    return str(delete(path, discard_results=discard_results))


def freeze_study(path: str) -> dict:
    """Freeze a study on a snapshot of its plant (flowsheet, models, data), so
    later edits of the flowsheet do not make it stale.

    Parameters
    ----------
    path : str
        The study folder.

    Returns
    -------
    dict
        The study's status (see ``study_status``).
    """
    from aquakin.study import freeze_study as freeze

    freeze(path)
    return study_status(path)


def unfreeze_study(path: str, discard_results: bool = False) -> dict:
    """Make a frozen study follow the project's flowsheet again. This deletes
    its results, which describe the snapshot, not the live plant; copy_study
    first to keep them.

    Parameters
    ----------
    path : str
        The study folder.
    discard_results : bool, optional
        Agree to delete the results; without it a study with results is refused.

    Returns
    -------
    dict
        The study's status (see ``study_status``).
    """
    from aquakin.study import unfreeze_study as unfreeze

    unfreeze(path, discard_results=discard_results)
    return study_status(path)


def project_settings(project: str) -> dict:
    """Read a project's settings (its ``aquakin.yaml``): ``csv``, the style its
    study runs write CSV tables in (``standard``: ``,`` between fields and
    ``.`` decimals; ``excel-comma-decimal``: ``;`` and ``,``, for a spreadsheet
    where the decimal mark is a comma).

    Parameters
    ----------
    project : str
        The project folder.

    Returns
    -------
    dict
        ``csv``, ``csv_styles`` (every style), ``file`` and ``set`` (whether
        the project names its style, or the default applies).
    """
    from aquakin.study import project_settings as settings

    return settings(project)


def set_csv_style(project: str, style: str) -> dict:
    """Set the style a project's study runs write their CSV tables in. Results
    already written keep their style (every reader reads both), and no study
    goes stale. Only set it when the user asked.

    Parameters
    ----------
    project : str
        The project folder.
    style : str
        ``standard`` or ``excel-comma-decimal`` (see ``project_settings``).

    Returns
    -------
    dict
        The project's settings, as ``project_settings`` gives them.
    """
    from aquakin.study import set_csv_style as set_style

    return set_style(project, style)


#: The tools here and what each may do to the user's files: ``"read"`` reads
#: only, ``"write"`` adds files or records, ``"overwrite"`` may replace or
#: delete what is there (given its ``replace`` / ``discard_results``).
TOOLS = (
    (new_project, "write"),
    (write_flowsheet, "overwrite"),
    (list_studies, "read"),
    (study_settings, "read"),
    (study_choices, "read"),
    (preview_table, "read"),
    (read_study, "read"),
    (create_study, "write"),
    (update_study, "overwrite"),
    (estimate_results, "read"),
    (run_study, "overwrite"),
    (study_status, "read"),
    (cancel_study, "write"),
    (study_results, "read"),
    (query_results, "read"),
    (mass_balance, "read"),
    (copy_study, "write"),
    (rename_study, "write"),
    (delete_study, "overwrite"),
    (freeze_study, "write"),
    (unfreeze_study, "overwrite"),
    (project_settings, "read"),
    (set_csv_style, "overwrite"),
)
