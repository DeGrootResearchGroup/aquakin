"""Deleting and renaming a study (owner's decisions on #1107).

A delete never removes a folder: it moves the study to the project's
``trash/`` folder, from which a mistake is undone by moving it back, and a
study with results moves only when the call says ``discard_results=True``. A
frozen study is deleted the same way. A study another study names (a
posterior's ``fit:``, an evaluation's ``simulation:``) is neither deleted nor
renamed: the message names the studies to change first, so nothing is left
pointing at a study that is gone.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import yaml

from aquakin.study.common import STUDY_FILE, StudyError
from aquakin.study.running import refuse_while_running
from aquakin.study.study import _SOURCES, _folder, check_study, load_study
from aquakin.utils.yaml_text import load_yaml, read_yaml_text

__all__ = ["TRASH_DIR", "delete_study", "rename_study"]

#: The folder of a project that holds deleted studies, one folder each.
TRASH_DIR = "trash"


def delete_study(path, discard_results: bool = False) -> Path:
    """Delete a study by moving it to its project's ``trash/`` folder.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    discard_results : bool, optional
        Delete a study that has results (default ``False``: such a study is
        refused, so results are never set aside unasked). A frozen study needs
        it as any study with results does.

    Returns
    -------
    pathlib.Path
        Where the study now is: ``<project>/trash/<name>-<date and time>``. Move
        it back under ``studies/`` to restore it.

    Raises
    ------
    StudyError
        If the study is running, another study names it, or it has results and
        ``discard_results`` is not given.
    """
    folder = _folder(path)
    load_study(folder)
    refuse_while_running(folder, "delete")
    _refuse_if_named(folder, "delete")
    if check_study(folder).has_results and not discard_results:
        raise StudyError(
            f"study {folder.name} has results; delete it with discard_results=True (it is "
            f"moved to the project's {TRASH_DIR}/ folder, from which it can be moved back), "
            f"or copy it first with copy_study"
        )
    trash = folder.parent.parent / TRASH_DIR
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dest, i = trash / f"{folder.name}-{stamp}", 2
    while dest.exists():  # two deletes of one name within a second
        dest, i = trash / f"{folder.name}-{stamp}-{i}", i + 1
    trash.mkdir(exist_ok=True)
    return folder.rename(dest)


def rename_study(path, name: str) -> Path:
    """Rename a study, results included.

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.
    name : str
        Its new folder name (letters, digits, ``_`` and ``-``).

    Returns
    -------
    pathlib.Path
        The renamed study folder.

    Raises
    ------
    StudyError
        If ``name`` is not a valid name or a study of that name exists, the
        study is running, or another study names it.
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
    refuse_while_running(folder, "rename")
    _refuse_if_named(folder, "rename")
    return folder.rename(dest)


def _refuse_if_named(folder: Path, action: str) -> None:
    """Raise if another study of the project names this one as its source.

    Each study file is read as YAML only, so a study that does not validate
    still counts; one that is not YAML at all names nothing.
    """
    naming = []
    for other in sorted(folder.parent.glob(f"*/{STUDY_FILE}")):
        if other.parent == folder:
            continue
        try:
            data = load_yaml(read_yaml_text(other))
        except yaml.YAMLError:
            continue  # unreadable: it names nothing until it is fixed
        study = (data.get("study") if isinstance(data, dict) else None) or {}
        kind = study.get("kind") if isinstance(study, dict) else None
        source = _SOURCES.get(kind) if isinstance(kind, str) else None
        if source is not None and study.get(source.field) == folder.name:
            naming.append(f"{other.parent.name} ({source.field}: {folder.name})")
    if naming:
        raise StudyError(
            f"study {folder.name} is named by {', '.join(naming)}; {action} or change "
            f"{'that study' if len(naming) == 1 else 'those studies'} first"
        )
