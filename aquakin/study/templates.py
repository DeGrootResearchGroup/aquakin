"""Start a project from a template: a shipped example project copied into a folder.

The templates are the folders of :mod:`aquakin.projects`, each a project laid
out as a user's is: ``flowsheet.yaml``, the model files it reads under
``models/``, and its studies under ``studies/<name>/study.yaml``, with no
results. :func:`project_templates` lists them from those folders, so a template
is added by adding its folder; :func:`new_project` copies one, file by file,
into a folder of the user's and never writes over a file that is there.
"""

from __future__ import annotations

from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

from aquakin.study.common import SPEC_FILE, STUDIES_DIR, STUDY_FILE, StudyError
from aquakin.utils.yaml_text import load_yaml

__all__ = ["new_project", "project_templates"]

#: The package whose folders are the templates.
_TEMPLATES = "aquakin.projects"


def _templates() -> dict[str, Traversable]:
    """Each template's folder by name: every folder holding a flowsheet."""
    root = files(_TEMPLATES)
    return {
        entry.name: entry
        for entry in sorted(root.iterdir(), key=lambda e: e.name)
        if entry.is_dir() and (entry / SPEC_FILE).is_file()
    }


def _files(folder: Traversable, prefix: str = "") -> list[tuple[str, Traversable]]:
    """Every file of a template, by its path in the project (``/``-separated)."""
    found = []
    for entry in sorted(folder.iterdir(), key=lambda e: e.name):
        if entry.name.startswith(("_", ".")):
            continue
        path = f"{prefix}{entry.name}"
        if entry.is_dir():
            found += _files(entry, f"{path}/")
        else:
            found.append((path, entry))
    return found


def _template(name: str) -> Traversable:
    templates = _templates()
    if name not in templates:
        raise StudyError(f"no template {name!r}: the templates are {', '.join(templates)}")
    return templates[name]


def _studies(folder: Traversable) -> list[dict]:
    """Each study of a template: its name, kind and description."""
    studies = folder / STUDIES_DIR
    if not studies.is_dir():
        return []
    found = []
    for entry in sorted(studies.iterdir(), key=lambda e: e.name):
        if (entry / STUDY_FILE).is_file():
            study = load_yaml((entry / STUDY_FILE).read_text(encoding="utf-8"))["study"]
            found.append(
                {
                    "name": entry.name,
                    "kind": study["kind"],
                    "description": study.get("description", ""),
                }
            )
    return found


def project_templates() -> list[dict]:
    """The templates a new project can start from.

    Returns
    -------
    list of dict
        One per template, by name: ``name`` (what :func:`new_project` takes),
        ``plant`` (the flowsheet's own name), ``models`` (the models it names),
        ``units`` (how many units it has), ``studies`` (each ``name``,
        ``kind`` and ``description``) and ``files`` (every file it copies, as
        a path in the project).

    Examples
    --------
    >>> from aquakin.study import project_templates
    >>> [t["name"] for t in project_templates()]
    ['bsm1', 'bsm2']
    """
    listed = []
    for name, folder in _templates().items():
        spec = load_yaml((folder / SPEC_FILE).read_text(encoding="utf-8"))
        listed.append(
            {
                "name": name,
                "plant": spec.get("name", name),
                "models": list(spec.get("models") or {}),
                "units": len(spec.get("units") or {}),
                "studies": _studies(folder),
                "files": [path for path, _ in _files(folder)],
            }
        )
    return listed


def new_project(folder, template: str) -> dict:
    """Start a project in ``folder`` from a template: its flowsheet, the model
    files it reads and its studies (none of them run).

    The folder may exist and hold other files, but nothing is written over: if
    any file the template copies, or any of its study folders, is already
    there, nothing is copied.

    Parameters
    ----------
    folder : str or pathlib.Path
        The project folder, made if it does not exist.
    template : str
        The template's name (:func:`project_templates`).

    Returns
    -------
    dict
        ``project`` (the folder), ``flowsheet`` (its flowsheet file),
        ``files`` (each file written, as a path in the project) and
        ``studies`` (the study folders made).

    Raises
    ------
    StudyError
        If there is no such template, ``folder`` is a file, or the folder
        already holds a file or study the template would write.

    Examples
    --------
    >>> from aquakin.study import new_project, run_study
    >>> made = new_project("my-plant", "bsm1")  # doctest: +SKIP
    >>> run_study("my-plant/studies/steady")  # doctest: +SKIP
    """
    source = _template(template)
    project = Path(folder)
    if project.exists() and not project.is_dir():
        raise StudyError(f"{project} is a file: a project is a folder")
    copied = _files(source)
    studies = [s["name"] for s in _studies(source)]
    taken = [f"{STUDIES_DIR}/{s}" for s in studies if (project / STUDIES_DIR / s).exists()]
    there = taken + [
        path
        for path, _ in copied
        if (project / path).exists() and not any(path.startswith(f"{t}/") for t in taken)
    ]
    if there:
        raise StudyError(
            f"{project} already holds {', '.join(there)}: start the "
            f"{template} project in an empty folder, or one without these"
        )
    for path, entry in copied:
        target = project / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(entry.read_bytes())
    return {
        "project": str(project),
        "flowsheet": str(project / SPEC_FILE),
        "files": [path for path, _ in copied],
        "studies": [str(project / STUDIES_DIR / s) for s in studies],
    }
