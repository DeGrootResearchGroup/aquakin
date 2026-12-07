"""Starting a project from a template: the New project dialog.

A template is a benchmark plant aquakin ships (its flowsheet, the model files
it reads and its studies). The worker lists them (``project_templates``) and
copies one into a folder (``new_project``, aquakin's
:func:`aquakin.study.new_project`), which never writes over a file there; the
editor then opens the new flowsheet, so its studies are listed at once.

Each function is bound onto :class:`~aquakin_ui.app.Editor` as a method
(``self`` is the editor).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aquakin_ui.app import Editor


def template_item(template: dict) -> dict:
    """One template as the dialog lists it: its name, and a line on what it
    holds (units, models and studies)."""
    studies = template["studies"]
    count = f"{len(studies)} study" if len(studies) == 1 else f"{len(studies)} studies"
    names = ", ".join(s["name"] for s in studies)
    return {
        "name": template["name"],
        "title": template["plant"],
        "subtitle": (
            f"{template['units']} units · {', '.join(template['models'])} · "
            f"{count}{': ' + names if names else ''}"
        ),
    }


def new_project_dialog(self: Editor, pending: list[dict] | None = None) -> None:
    """Show the New project dialog, with the unit form's unapplied edits
    applied first; the templates are asked of the worker the first time."""
    if not self._apply_pending(pending):
        return
    self.state.project_error = ""
    if self.state.project_templates:
        self.state.project_open = True
        return

    def done(templates):
        if isinstance(templates, Exception):
            self.say(f"could not list the project templates: {templates}")
            return
        self.state.project_templates = [template_item(t) for t in templates]
        if templates:
            self.state.project_template = templates[0]["name"]
        self.state.project_open = True

    self._off_page(lambda: self.worker.request("project_templates"), done)


def create_project(self: Editor, template: str | None, folder: str | None) -> None:
    """Start the ``template`` project in ``folder`` and open its flowsheet,
    asking first when this flowsheet has unsaved edits.

    The dialog closes while the question is asked; a refusal (the folder
    already holds the template's files, say) opens it again with the
    worker's message, so nothing typed is lost."""
    typed = str(folder or "").strip()
    if not template:
        self.state.project_error = "choose a template"
        return
    if not typed:
        self.state.project_error = "type the folder to start the project in"
        return
    target = Path(typed).expanduser().resolve()
    self.state.project_error = ""
    self.state.project_open = False
    self._unless_unsaved(
        lambda: self._start_project(template, target),
        f"Start the {template} project in {target} and leave the unsaved edits of this flowsheet?",
    )


def _start_project(self: Editor, template: str, folder: Path) -> None:
    def done(made):
        if isinstance(made, Exception):
            self.state.project_error = str(made)
            self.state.project_open = True
            return
        self.open(made["flowsheet"])

    self._off_page(
        lambda: self.worker.request("new_project", folder=str(folder), template=template), done
    )
