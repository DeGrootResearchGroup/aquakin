"""The project's studies: listing them through the worker, running them (each run
a :class:`~aquakin_ui.jobs.StudyRun` process of its own, never a worker
request), freezing, copying, Simulate, the results view and the study dialog's
actions, and the questions asked before results are replaced or deleted.

Each function is bound onto :class:`~aquakin_ui.app.Editor` as a method
(``self`` is the editor); the Studies tab and its dialogs are drawn by
:mod:`aquakin_ui.study_page`.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from aquakin_ui.files import _digest
from aquakin_ui.results import (
    NOT_RECORDED,
    SIMULATE,
    analysis_view,
    channels_of,
    series_streams,
    steady_table,
    unmet_limits,
    warning_heading,
    warning_lines,
)
from aquakin_ui.study_form import draft_for, fields_for, missing, study_from
from aquakin_ui.worker import WorkerError

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


#: The study the Simulate button sets up and runs for a project's flowsheet.yaml;
#: another spec in the folder gets its own, ``simulation_<file name>``.
SIMULATION = "simulation"
#: The spec a study follows unless its ``flowsheet:`` says otherwise.
DEFAULT_SPEC = "flowsheet.yaml"


def simulation_name(spec: Path) -> str:
    """The name of the Simulate study of the spec file ``spec``."""
    if spec.name == DEFAULT_SPEC:
        return SIMULATION
    return SIMULATION + "_" + re.sub(r"[^A-Za-z0-9_-]", "_", spec.stem)


def study_file(folder: str) -> Path:
    """The settings file of the study in ``folder``."""
    return Path(folder) / "study.yaml"


def _project(self: Editor) -> Path | None:
    """The project folder: the flowsheet file's (``None`` before it has one)."""
    spec = self._spec_file()
    return spec.parent if spec is not None else None


def refresh_studies(self: Editor) -> None:
    """List the project's studies with where each stands (off the page's thread)."""
    project = self._project()
    if project is None:
        self._list([])
        return

    def read():
        studies = self.worker.request("list_studies", project=str(project))
        return studies, self.worker.request("project_settings", project=str(project))

    def done(found):
        if isinstance(found, Exception):
            self.say(f"could not list the studies: {found}")
            return
        studies, settings = found
        self.state.csv_style = settings["csv"]
        self._list(studies)

    self._off_page(read, done)


def _study(self: Editor, name: str) -> dict | None:
    return next((st for st in self.state.studies if st["name"] == name), None)


def run_study(self: Editor, name: str, pending: list[dict] | None = None) -> None:
    """Run a study; ask first when that would replace its results. One that
    follows the open flowsheet is not run while aquakin cannot build it."""
    if not self._apply_pending(pending):
        return
    study = self._study(name)
    if study is None or name in self._runs:
        return
    if _follows_drawing(self, study):
        _when_built(self, name, lambda: _run_checked(self, name))
    else:
        _run_checked(self, name)


def _follows_drawing(self: Editor, study: dict) -> bool:
    """Whether a run of ``study`` runs the open flowsheet, not a frozen
    snapshot, another file of the project or a reactor."""
    spec, flowsheet = self._spec_file(), study.get("flowsheet")
    if spec is None or not flowsheet or study.get("frozen") or study.get("reactor"):
        return False
    return Path(flowsheet).resolve() == spec.resolve()


def _when_built(self: Editor, name: str, then) -> None:
    """``then()``, unless the Checks tab reports that aquakin cannot build the
    flowsheet as drawn (a required setting not given): then say why, and run
    nothing. aquakin is asked again first, as a file the error names may be
    there now. A drawing not checked yet is run: a run that cannot build the
    plant fails with the same message, and leaves earlier results as they were."""
    key, spec, base = self._plant_request()
    checked, last = self._plant_check
    refused = checked == key and last is not None and not last["ok"]
    if not refused and not self.unit_errors():
        then()
        return

    def done(plant):
        self._plant_check = (key, plant)
        if plant["ok"]:
            then()
        else:
            self.say(f"{name} was not run, as the plant does not build: {plant['error']}")

    self._off_page(lambda: self._ask_plant(spec, base), done)


def _run_checked(self: Editor, name: str) -> None:
    """:func:`run_study`, once the flowsheet is known to build."""
    study = self._study(name)
    if study is None or name in self._runs:
        return
    if not study.get("frozen") and self._unsaved():
        # A live study runs the flowsheet's file: bring it up to the drawing.
        self.save(then=lambda: _run_checked(self, name), path=self._spec_file())
        return
    if not study["has_results"]:
        # Not run, failed or cancelled: no results to replace.
        self._start_run(study, replace=False)
        return
    if not self.state.ask_replace:
        self._start_run(study, replace=True)
        return
    self._ask(
        "run",
        name,
        f"Replace the results of {name}?",
        "Running the study again replaces its results. Copy the study first to keep them.",
        "Replace results",
    )


def unfreeze_study(self: Editor, name: str) -> None:
    """Unfreeze a study; ask first when that deletes its results."""
    study = self._study(name)
    if study is None:
        return
    if not study["has_results"]:  # nothing to delete
        self._worker_study("unfreeze_study", study, discard_results=True)
        return
    self._ask(
        "unfreeze",
        name,
        f"Unfreeze {name} and delete its results?",
        "Unfreezing makes the study follow the flowsheet again. Its results were "
        "computed on its frozen snapshot, so they are deleted. Copy the study first to "
        "keep them.",
        "Unfreeze and delete",
    )


def freeze_study(self: Editor, name: str) -> None:
    study = self._study(name)
    if study is not None:
        self._worker_study("freeze_study", study)


def copy_study(self: Editor, name: str, then=None) -> None:
    """Copy a study beside it as ``<name>_copy`` (``_copy2``, ... if taken)."""
    study = self._study(name)
    if study is None:
        return
    taken = {st["name"] for st in self.state.studies}
    new, i = f"{name}_copy", 2
    while new in taken:
        new, i = f"{name}_copy{i}", i + 1
    self._worker_study("copy_study", study, then=then, name=new)


def delete_study(self: Editor, name: str) -> None:
    """Delete a study, which moves it to the project's ``trash/`` folder; ask
    first, and offer a copy when it has results."""
    study = self._study(name)
    if study is None:
        return
    text = (
        "Its folder is moved to the project's trash/ folder, from which moving it back "
        "under studies/ restores it."
    )
    if study["has_results"]:
        text += " Its results go with it; copy the study first to keep them here."
    self._ask("delete", name, f"Delete {name}?", text, "Delete", copy=bool(study["has_results"]))


def rename_study(self: Editor, name: str) -> None:
    """Ask for a study's new name (its results keep their place in it)."""
    if self._study(name) is None:
        return
    self.state.study_rename_to = name
    self._ask(
        "rename",
        name,
        f"Rename {name}",
        "Its results go with it. A study another study names (a posterior's fit, an "
        "evaluation's simulation) is renamed only once that study names another.",
        "Rename",
        copy=False,
    )


def simulate(self: Editor, pending: list[dict] | None = None) -> None:
    """Run the plant: save the flowsheet if it changed, set up the project's
    ``simulation`` study the first time (the plant at steady state, saving the
    streams that leave it), run it, and show its results when it finishes."""
    if not self._apply_pending(pending):
        return
    if self._simulation() in self._runs:
        self.state.panel = "studies"
        return
    spec = self._spec_file()
    if spec is None:
        self.say(
            "the flowsheet has no file yet: type where to keep it in the path field "
            "(a .yaml file in the folder of its project), then Simulate"
        )
        return

    def run():
        if self._unsaved() or not spec.exists():
            self.save(then=lambda: self._run_simulation(spec), path=spec)
        else:
            self._run_simulation(spec)

    _when_built(self, self._simulation(), run)


def _simulation(self: Editor) -> str:
    """The name of the open spec's Simulate study."""
    spec = self._spec_file()
    return simulation_name(spec) if spec is not None else SIMULATION


def _run_simulation(self: Editor, spec: Path) -> None:
    project = spec.parent
    name = simulation_name(spec)

    def work():
        listed = self.worker.request("list_studies", project=str(project))
        study = next((st for st in listed if st["name"] == name), None)
        if study is None:
            settings = self.worker.request("simulation_study", spec=str(spec))
            self.worker.request(
                "create_study",
                project=str(project),
                name=name,
                study={**settings, "flowsheet": str(spec)},
            )
        elif study.get("reactor"):
            raise ValueError(f"study {name} studies a reactor, not the flowsheet")
        elif study["flowsheet"] is None:  # its study.yaml cannot be read
            raise ValueError("; ".join(study["reasons"]))
        elif not study["frozen"] and Path(study["flowsheet"]).resolve() != spec.resolve():
            # The study must follow this spec: a copy or a hand edit may point
            # it at another file of the folder. (A frozen one is refused below.)
            settings = self.worker.request("read_study", path=study["path"])
            self.worker.request(
                "update_study", path=study["path"], study={**settings, "flowsheet": str(spec)}
            )
        return self.worker.request("list_studies", project=str(project))

    def done(studies):
        if isinstance(studies, Exception):
            self.say(f"could not set up the simulation: {studies}")
            return
        self._list(studies)
        self.state.panel = "studies"
        if (self._study(name) or {}).get("frozen"):
            self.say(
                f"{name} is frozen on a snapshot of the plant, so it would not simulate "
                f"the flowsheet as drawn; unfreeze it (or remove it) to simulate"
            )
            return
        self._show_when_done.add(name)
        _run_checked(self, name)

    self._off_page(work, done)


def _init_results(self: Editor) -> None:
    """The results dialog's state, closed and empty."""
    s = self.state
    s.results_open = False
    s.results_title = ""
    s.results_folder = ""
    s.results_files = []
    s.results_note = ""
    s.results_warnings = []
    s.results_warned_heading = ""
    s.results_unrecorded = ""
    s.results_mode = "steady"
    s.results_measured = {"columns": [], "rows": []}
    s.results_streams = {"columns": [], "rows": []}
    s.results_stream = ""
    s.results_stream_choices = []
    s.results_channel_choices = []
    s.results_channels = []
    s.results_charts = []
    s.results_view_charts = []
    s.results_lines = []
    s.results_unmet = ""
    s.results_tables = []


def show_results(self: Editor, name: str) -> None:
    """Open a study's results: a simulation at steady state as tables, a run
    in time as a chart per channel, any other kind as its own view
    (``results.ANALYSIS_VIEWS``) with its charts, and a scenarios study run in
    time also a chart per channel of a stream across its runs. Where the study stands comes with the
    results, so a run that just finished is shown as it ended."""
    study = self._study(name)
    if study is None:
        return
    path = study["path"]

    def read():
        results = self.worker.request("study_results", path=path)
        # Another kind's charts come drawn: a run in time's, a stream at a time
        # (show_charts).
        if results["kind"] != SIMULATE:
            results["charts"] = self.worker.request("study_charts", path=path)
        results["path"] = path  # where show_charts asks for the charts of
        return results

    def done(results):
        if isinstance(results, Exception):
            self.say(f"could not read the results of {name}: {results}")
            return
        s = self.state
        self._results = results
        s.results_title = f"Results of {name}"
        s.results_folder = str(Path(path) / "results")
        s.results_files = results["files"]
        reasons = results["reasons"]
        s.results_note = (
            f"Run the study again for up-to-date results: {'; '.join(reasons)}." if reasons else ""
        )
        s.results_warnings = warning_lines(results["warnings"])
        s.results_warned_heading = warning_heading(results["warnings"])
        s.results_unrecorded = NOT_RECORDED if results["warnings"] is None else ""
        units = results.get("units") or {}
        if results["kind"] != SIMULATE:
            s.results_mode = "analysis"
            view = analysis_view(results)
            s.results_lines = view["lines"]
            s.results_unmet = unmet_limits(results)
            s.results_tables = view["tables"]
            s.results_view_charts = view["charts"]
            # Scenarios run in time also chart a stream across their runs.
            streams = series_streams(results["run_index"]) if "run_index" in results else []
            s.results_stream_choices = streams
            s.results_charts = []
            if streams:
                self.choose_results_stream(streams[0])
        elif results["steady"]:
            s.results_mode = "steady"
            s.results_measured = steady_table(results.get("measured") or {}, units)
            s.results_streams = steady_table(results.get("streams") or {}, units)
        else:
            s.results_mode = "time"
            streams = series_streams(results["index"])
            s.results_stream_choices = streams
            self.choose_results_stream(streams[0] if streams else "")
        s.results_open = True

    self._off_page(read, done)


def choose_results_stream(self: Editor, stream: str) -> None:
    """Show ``stream``'s charts: its measurements, or its flow and first species
    (across the runs, for a scenarios study run in time)."""
    self.state.results_stream = stream
    # A scenarios study's own index has no series: one run's says what each holds.
    index = self._results.get("run_index") or self._results["index"]
    channels = channels_of(index, stream) if stream else []
    self.state.results_channel_choices = channels
    measured = channels_of(index, stream, ("measured",))
    self.show_charts(measured or channels[:4])


def show_charts(self: Editor, channels: list[str]) -> None:
    """Show a chart per channel of the chosen stream (each on its own axis),
    drawn by the worker from only those columns."""
    stream = self.state.results_stream
    channels = list(channels)
    self.state.results_channels = channels
    if not channels:
        self.state.results_charts = []
        return
    path = self._results["path"]

    def read():
        return self.worker.request("study_charts", path=path, stream=stream, channels=channels)

    def done(charts):
        if isinstance(charts, Exception):
            self.say(f"could not read the series of {stream}: {charts}")
            return
        self.state.results_charts = charts

    self._off_page(read, done)


def _plant_choices(self: Editor) -> dict:
    """What a study of the flowsheet as drawn may name; aquakin's answer when
    the plant builds, else the drawn units' output ports (names typed into
    the dialog are checked when the study is written)."""
    spec = self.doc.to_spec(layout=False)
    base = str(self.doc.base_dir) if self.doc.base_dir else str(self._project())
    try:
        return self.worker.request("plant_choices", spec=spec, base_dir=base)
    except WorkerError:
        ports = [f"{uid}.{port}" for uid in self.doc.units for port in self.doc.ports(uid)[1]]
        # The units something flows into (an influent has no state to save).
        units = [uid for uid in self.doc.units if self.doc.ports(uid)[0]]
        return {"streams": ports, "parameters": [], "channels": {}, "units": units}


def _open_study_dialog(
    self: Editor, form: dict, *, title: str, kind: str, study: dict | None, editing: str
):
    def done(choices):
        if isinstance(choices, Exception):
            choices = {"streams": [], "parameters": [], "channels": {}, "units": []}
        s = self.state
        s.study_kinds = [
            {"title": k["label"], "value": k["kind"], "summary": k["summary"]}
            for k in form["kinds"]
            if k["fields"]  # a kind with none studies only a reactor, which the form cannot
        ]
        s.study_choices = choices
        s.study_kind = kind
        s.study_fields = fields_for(form, kind)
        s.study_draft = draft_for(form, kind, study)
        s.study_editing = editing
        s.study_error = ""
        s.study_dialog_title = title
        s.study_dialog_open = True

    self._off_page(self._plant_choices, done)


def _with_form(self: Editor, then: Callable[[dict], None]) -> None:
    """Run ``then(form)`` once the worker's study form is known."""
    if self._study_form is not None:
        then(self._study_form)
        return

    def done(form):
        if isinstance(form, Exception):
            self.say(f"could not read the study settings: {form}")
            return
        self._study_form = form
        then(form)

    self._off_page(lambda: self.worker.request("study_form"), done)


def new_study(self: Editor) -> None:
    """Open the dialog for a new study (a simulation to start with)."""
    if self._project() is None:
        self.say("save the flowsheet first: its studies are kept in its folder")
        return
    self.state.study_name = ""
    self._with_form(
        lambda form: self._open_study_dialog(
            form, title="New study", kind="simulate", study=None, editing=""
        )
    )


def edit_study(self: Editor, name: str) -> None:
    """Open the dialog on a study's settings."""
    study = self._study(name)
    if study is None:
        return
    if study.get("reactor"):
        # The dialog shows a flowsheet study's fields; saving would drop the reactor's.
        self.say(f"{name} studies a reactor: edit its study.yaml to change it")
        return

    def read():
        # The digest first: a change made while reading is then one the save refuses.
        return _digest(study_file(study["path"])), self.worker.request(
            "read_study", path=study["path"]
        )

    def opened(answer):
        if isinstance(answer, Exception):
            self.say(f"could not read study {name}: {answer}")
            return
        digest, settings = answer
        self.state.study_name = name
        # The form has no flowsheet field: the study keeps the spec it follows.
        self._study_edited = settings.get("flowsheet"), digest
        self._with_form(
            lambda form: self._open_study_dialog(
                form,
                title=f"Edit {name}",
                kind=settings["kind"],
                study=settings,
                editing=study["path"],
            )
        )

    self._off_page(read, opened)


def set_study_kind(self: Editor, kind: str, draft: dict) -> None:
    """Change the dialog's kind, keeping the values of the fields both kinds have."""

    def change(form: dict) -> None:
        fresh = draft_for(form, kind)
        for name in fresh:
            if name in draft:
                fresh[name] = draft[name]
        self.state.study_kind = kind
        self.state.study_fields = fields_for(form, kind)
        self.state.study_draft = fresh

    self._with_form(change)


def save_study_dialog(self: Editor, name: str, kind: str, draft: dict) -> None:
    """Write the study the dialog describes (create it, or replace its settings)."""
    self._with_form(lambda form: self._write_study(form, name, kind, draft))


def _write_study(self: Editor, form: dict, name: str, kind: str, draft: dict) -> None:
    try:
        study = study_from(form, kind, draft)
    except ValueError as exc:
        self.state.study_error = str(exc)
        return
    editing = self.state.study_editing
    name = (name or "").strip()
    if not editing and not name:
        self.state.study_error = "Give the study a name."
        return
    needed = missing(form, kind, study)
    if needed:
        self.state.study_error = needed
        return
    if editing:
        flowsheet, digest = self._study_edited
        if _digest(study_file(editing)) != digest:
            self.state.study_error = (
                f"{name} has changed on disk since it was opened here (another window or "
                f"program saved it); close this and edit it again"
            )
            return
        if flowsheet:
            study["flowsheet"] = flowsheet
        work = lambda: self.worker.request("update_study", path=editing, study=study)
    else:
        # Only a kind that runs on a flowsheet names one (a posterior runs on its fit's).
        if next((k for k in form["kinds"] if k["kind"] == kind), {}).get("flowsheet", True):
            study["flowsheet"] = str(self._spec_file())
        project = str(self._project())
        default = self.settings["csv_style"]

        def work():
            # The user's default style is the project's from its first study on,
            # unless the project already names one.
            if not self.worker.request("project_settings", project=project)["set"]:
                self.worker.request("set_csv_style", project=project, style=default)
            return self.worker.request("create_study", project=project, name=name, study=study)

    def done(result):
        if isinstance(result, Exception):
            self.state.study_error = str(result)
            return
        self.state.study_dialog_open = False
        self.say(f"{'updated' if editing else 'created'} study {name}", error=False)
        self.refresh_studies()

    self._off_page(work, done)


def _ask(
    self: Editor, action: str, name: str, title: str, text: str, confirm: str, copy: bool = True
) -> None:
    """Ask a question about a study; ``copy`` offers to copy it first."""
    self._study_action = (action, name)
    self.state.study_confirm_copy = copy
    self.state.study_confirm_kind = action
    self.state.study_confirm_dont_ask = False
    self.state.study_confirm_title = title
    self.state.study_confirm_text = text
    self.state.study_confirm_label = confirm
    self.state.study_confirm_open = True


def set_ask_replace(self: Editor, ask: bool) -> None:
    """Whether a run asks before replacing a study's results; kept as the
    user's preference (the Studies tab's switch, or "Don't ask again")."""
    self.state.ask_replace = ask
    if ask != self.settings["ask_before_replacing"]:
        if not self.settings.set("ask_before_replacing", ask):
            self.say(f"could not save the preference to {self.settings.path}")


def set_csv_style(self: Editor, style: str) -> None:
    """The style the project's runs write CSV tables in (the Studies tab's
    choice); kept as the user's default for the projects they set up next."""
    project = self._project()
    if project is None:
        self.say("save the flowsheet first: the style is kept in its project folder")
        return
    if style != self.settings["csv_style"] and not self.settings.set("csv_style", style):
        self.say(f"could not save the preference to {self.settings.path}")
    # Shown at once; put back if refused, so the page (which trame updates only
    # on a change) shows the project's style again.
    previous, self.state.csv_style = self.state.csv_style, style

    def done(settings):
        if isinstance(settings, Exception):
            self.state.csv_style = previous
            self.say(f"could not set the CSV style: {settings}")
            return
        self.state.csv_style = settings["csv"]

    request = lambda: self.worker.request("set_csv_style", project=str(project), style=style)
    self._off_page(request, done)


def answer_study(self: Editor, choice: str) -> None:
    """The answer to a study question: ``"cancel"``, ``"copy"`` (copy, then go
    ahead) or ``"go"``."""
    self.state.study_confirm_open = False
    action, self._study_action = self._study_action, None
    if action is None or choice == "cancel":
        if action is not None:
            self._show_when_done.discard(action[1])  # it will not run now
        return
    kind, name = action
    if kind == "run" and self.state.study_confirm_dont_ask:
        self.set_ask_replace(False)

    actions = {  # each question's own action: an unknown kind raises
        "run": lambda study: self._start_run(study, replace=True),
        "unfreeze": lambda study: self._worker_study("unfreeze_study", study, discard_results=True),
        "delete": lambda study: self._worker_study("delete_study", study, discard_results=True),
        "rename": lambda study: self._worker_study(
            "rename_study", study, name=self.state.study_rename_to.strip()
        ),
    }
    act = actions[kind]

    def go():
        study = self._study(name)
        if study is not None:
            act(study)

    if choice == "copy":  # keep a copy of the study and its results, then go ahead
        self.copy_study(name, then=go)
    else:
        go()


def _start_run(self: Editor, study: dict, *, replace: bool) -> None:
    name = study["name"]
    try:
        self._loop = asyncio.get_running_loop()
    except RuntimeError:
        self._loop = None
    self.state.study_progress = {
        **self.state.study_progress,
        name: {"fraction": None, "message": "starting"},
    }
    self._runs[name] = self.start_run(
        study["path"], lambda event: self._on_run_event(name, event), replace=replace
    )
    self._mark_running()

    def warned(estimate):
        # A run is never refused for its size; one that will write a lot says so.
        if isinstance(estimate, Exception):
            self.say(f"{name}: could not estimate the size of its results: {estimate}")
        elif estimate["warning"]:
            self.say(f"{name}: {estimate['warning']}")

    self._off_page(lambda: self.worker.request("estimate_results", path=study["path"]), warned)


def cancel_run(self: Editor, name: str) -> None:
    """Stop a study's run: this editor's own through its process, one another
    program started through the worker (it stops at its next checkpoint)."""
    run = self._runs.get(name)
    if run is not None:
        run.cancel()
        self.state.study_progress = {
            **self.state.study_progress,
            name: {**self.state.study_progress.get(name, {}), "message": "cancelling"},
        }
        return
    study = self._study(name)
    if study is not None and study.get("run"):
        self._worker_study(
            "cancel_study", study, then=lambda: self.say(f"{name}: cancelling", error=False)
        )


def _on_run_event(self: Editor, name: str, event: dict) -> None:
    # Called on the run's reader thread; the page's state is changed on its loop.
    if self._loop is not None and self._loop.is_running():
        self._loop.call_soon_threadsafe(self._apply_run_event, name, event)
    else:
        self._apply_run_event(name, event)


def _apply_run_event(self: Editor, name: str, event: dict) -> None:
    with self.state:
        progress = dict(self.state.study_progress)
        if event["event"] == "progress":
            progress[name] = {"fraction": event["fraction"], "message": event["message"]}
            self.state.study_progress = progress
            return
        progress.pop(name, None)
        self.state.study_progress = progress
        self._runs.pop(name, None)
        show = name in self._show_when_done
        self._show_when_done.discard(name)
        if event["event"] == "done":
            self.say(f"{name}: {event['state']}", error=bool(event["reasons"]))
            if show and event["has_results"]:
                self.show_results(name)
        elif event["event"] == "cancelled":
            self.say(f"{name}: cancelled", error=False)
        else:
            self.say(f"{name} failed: {event['error']}")
        self._mark_running()
        self.refresh_studies()


def _list(self: Editor, studies: list[dict]) -> None:
    """Show the worker's ``list_studies``: each study ``running`` when this
    editor runs it or the worker reports a run in progress (``run``: when it
    started and its progress, from whichever program)."""
    self._listed = studies
    self._mark_running()


def _mark_running(self: Editor) -> None:
    self.state.studies = [
        {
            **st,
            "run": st["running"],
            "running": st["name"] in self._runs or bool(st["running"]),
            "warned": warning_lines(st["warnings"]),
            "warned_heading": warning_heading(st["warnings"]),
        }
        for st in self._listed
    ]
    self.state.simulating = self._simulation() in self._runs


def stop_runs(self: Editor) -> None:
    """Cancel every run (when the editor closes)."""
    for run in list(self._runs.values()):
        run.cancel()
