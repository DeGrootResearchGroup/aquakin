"""A project's own settings: ``<project>/aquakin.yaml``.

A project is the folder holding a flowsheet and its ``studies/``. Its settings
apply to every study in it, whichever program runs the study (the editor, the
command line, an AI assistant), because they are kept in the project rather
than with one program or one person:

.. code-block:: yaml

    results:
      csv: excel-comma-decimal   # or standard (the default)

``results.csv`` is the style a run writes its CSV tables in
(:data:`aquakin.utils.result_files.CSV_STYLES`). A project without the file, or
without the setting, uses ``standard``. Changing it changes no result already
written (each file's style is read from the file) and does not make a study
stale: the next run writes the new style.
"""

from __future__ import annotations

from pathlib import Path

from aquakin.study.common import StudyError
from aquakin.utils.result_files import CSV_STYLES, write_text_atomic
from aquakin.utils.yaml_text import NotUTF8Error, dump_yaml, load_yaml, read_yaml_text

__all__ = ["PROJECT_FILE", "project_settings", "set_csv_style"]

#: A project's settings file. Its name is part of the stored format.
PROJECT_FILE = "aquakin.yaml"

#: The style a project without the setting writes.
DEFAULT_CSV_STYLE = "standard"


def _read(project: Path) -> dict:
    file = project / PROJECT_FILE
    if not file.is_file():
        return {}
    try:
        data = load_yaml(read_yaml_text(file))
    except NotUTF8Error as exc:
        raise StudyError(str(exc)) from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise StudyError(f"{file} is not a mapping of settings")
    return data


def project_settings(project) -> dict:
    """A project's settings, with the defaults filled in.

    Parameters
    ----------
    project : str or pathlib.Path
        The project folder.

    Returns
    -------
    dict
        ``{"csv": style, "csv_styles": [every style], "file": path, "set":
        bool}``; ``set`` says whether the project names its style (``False``:
        the default applies).

    Raises
    ------
    StudyError
        If ``aquakin.yaml`` is not a mapping, or names a style that is not one.
    """
    project = Path(project)
    results = _read(project).get("results") or {}
    if not isinstance(results, dict):
        raise StudyError(f"{project / PROJECT_FILE}: results is not a mapping")
    style = results.get("csv", DEFAULT_CSV_STYLE)
    if style not in CSV_STYLES:
        raise StudyError(
            f"{project / PROJECT_FILE}: results.csv {style!r} is not a style; "
            f"the styles are {list(CSV_STYLES)}"
        )
    return {
        "csv": style,
        "csv_styles": list(CSV_STYLES),
        "file": str(project / PROJECT_FILE),
        "set": "csv" in results,
    }


def project_csv_style(project) -> str:
    """The style the project's runs write their CSV tables in."""
    return project_settings(project)["csv"]


def set_csv_style(project, style: str) -> dict:
    """Set the style a project's runs write their CSV tables in.

    Every other setting in ``aquakin.yaml`` is kept.

    Parameters
    ----------
    project : str or pathlib.Path
        The project folder (it must exist).
    style : str
        One of :data:`aquakin.utils.result_files.CSV_STYLES`.

    Returns
    -------
    dict
        The project's settings, as :func:`project_settings` gives them.

    Raises
    ------
    StudyError
        If the folder does not exist, ``style`` is not a style, or the file
        holds something other than settings.
    """
    project = Path(project)
    if not project.is_dir():
        raise StudyError(f"no project folder {project}")
    if style not in CSV_STYLES:
        raise StudyError(f"{style!r} is not a CSV style; the styles are {list(CSV_STYLES)}")
    data = _read(project)
    results = data.get("results") or {}
    if not isinstance(results, dict):
        raise StudyError(f"{project / PROJECT_FILE}: results is not a mapping")
    data["results"] = {**results, "csv": style}
    write_text_atomic(project / PROJECT_FILE, dump_yaml(data))
    return project_settings(project)
