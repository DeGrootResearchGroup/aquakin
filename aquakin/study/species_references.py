"""Where a project's studies name a species a model edit removes.

A study is never rewritten for a model edit: every place a live study of the
edited flowsheet (or a reactor study of the edited model file, or of one that
extends it) names a removed
species blocks the edit until the study is changed. A frozen study reads its
snapshot, which the edit does not touch, and a study that reads another
study's results names no species of its own.

A study names a species where a string of its ``study.yaml`` is one (a measured
channel, an observed species), ends ``.<species>`` (a ``<stream>.<channel>``),
or is a measure expression that reads one; where a key of it is one (an
experiment's initial concentrations); and in the files it reads: a CSV
table's columns, and the keys of a YAML file (an initial state).
"""

from __future__ import annotations

import csv
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from aquakin.plant.measures import MeasureSyntaxError, is_measure_expression, parse_measure
from aquakin.plant.spec import _is_file_base
from aquakin.study.common import FROZEN_FILE, STUDIES_DIR, STUDY_FILE, StudyError
from aquakin.study.form import _NO_FLOWSHEET
from aquakin.study.simulate import _flowsheet
from aquakin.study.study import load_study
from aquakin.utils.result_files import CSV_ENCODING
from aquakin.utils.yaml_text import load_yaml


def reactor_model_files(project) -> list[Path]:
    """The model file of each live reactor study of ``project`` that has its own.

    Parameters
    ----------
    project : str or pathlib.Path
        The project folder (the one holding ``studies/``).

    Returns
    -------
    list of pathlib.Path
        Resolved, in the order of the studies; a study of a shipped model names
        none, and a file that is not there is left out.
    """
    files = (_reactor_file(folder, study) for folder, study in _live_studies(project))
    return [f for f in files if f is not None and f.is_file()]


def study_references(project, flowsheet, removed, *, model_file=None, derived=None) -> list[dict]:
    """Every place a study of ``project`` names a species of ``removed``.

    Parameters
    ----------
    project : str or pathlib.Path
        The project folder (the one holding ``studies/``).
    flowsheet : str or pathlib.Path
        The flowsheet the edited model belongs to: the studies of it are read.
    removed : sequence of str
        The species the edit removes.
    model_file : str or pathlib.Path, optional
        The edited model's file (a project model): the reactor studies of it are
        read too.
    derived : mapping of pathlib.Path to sequence of str, optional
        The files of the models that extend it, each with the species it loses:
        the reactor studies of one are read for those.

    Returns
    -------
    list of dict
        As :func:`aquakin.plant.species_references.species_references` gives
        them, each ``"block"``: ``path`` starts ``["studies", <name>]``.
    """
    flowsheet = Path(flowsheet).resolve()
    lost: dict[Path, set] = {Path(f).resolve(): set(sp) for f, sp in (derived or {}).items()}
    if model_file is not None:
        lost[Path(model_file).resolve()] = set(removed)
    found = []
    for study_folder, study in _live_studies(project):
        gone = _lost_by(study_folder, study, flowsheet, set(removed), lost)
        if not gone:
            continue
        name = study_folder.name
        raw = _read(study_folder / STUDY_FILE)
        found += _named(["studies", name], f"study '{name}'", raw, gone)
        found += _files(study_folder, name, raw, gone)
    return found


def _live_studies(project) -> Iterator[tuple[Path, Any]]:
    """Each study of ``project`` that is not frozen and reads, with its folder."""
    folder = Path(project) / STUDIES_DIR
    for path in sorted(folder.glob(f"*/{STUDY_FILE}")):
        study_folder = path.parent
        if (study_folder / FROZEN_FILE).is_file():
            continue
        try:
            study = load_study(study_folder)
        except StudyError:  # an unreadable study names nothing it could be held to
            continue
        yield study_folder, study


def _reactor_file(folder: Path, study) -> Path | None:
    """The model file a reactor study reads (``None``: a shipped model, or no reactor)."""
    if study.reactor is None or not _is_file_base(study.reactor.model):
        return None
    return (folder / study.reactor.model).resolve()


def _lost_by(folder: Path, study, flowsheet: Path, removed: set, lost: Mapping) -> set:
    """The species a study may no longer name: ``removed`` for one that builds its
    plant from ``flowsheet``, what its model file loses (``lost``) for a reactor's."""
    if study.reactor is not None:
        file = _reactor_file(folder, study)
        return set() if file is None else lost.get(file, set())
    if study.kind in _NO_FLOWSHEET:
        return set()  # it reads another study's results
    return removed if _flowsheet(folder, study) == flowsheet else set()


def _species_of(text: str, removed: set) -> set[str]:
    """The removed species a string of a study names (see the module docstring)."""
    if is_measure_expression(text):
        try:
            return {sp for sp, _ in parse_measure(text).weights} & removed
        except MeasureSyntaxError:
            return set()
    return {sp for sp in removed if text == sp or text.endswith(f".{sp}")}


def _named(path: list, what: str, value, removed: set) -> list[dict]:
    """Each place inside ``value`` (part of a study file) that names a removed
    species: a string that names it, or a key that is it (the mapping then
    names it)."""
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            for sp in sorted(_species_of(str(key), removed)):
                found.append(_block([*path, key], sp, f"{what}: {_field(path)} names {sp}"))
            found += _named([*path, key], what, item, removed)
    elif isinstance(value, list):
        for i, item in enumerate(value):
            found += _named([*path, i], what, item, removed)
    elif isinstance(value, str):
        found += [
            _block(path, sp, f"{what}: {_field(path)} names {sp}")
            for sp in sorted(_species_of(value, removed))
        ]
    return found


def _field(path: list) -> str:
    """A place in a study file as the user reads it: its keys after the study's
    name and the file's top-level ``study:``."""
    return ".".join(map(str, path[3:]))


def _files(folder: Path, name: str, value, removed: set, path=None) -> list[dict]:
    """Each file the study names (a table, an initial state) that names a removed species."""
    path = path or ["studies", name]
    if isinstance(value, dict):
        return [
            r
            for key, item in value.items()
            for r in _files(folder, name, item, removed, [*path, key])
        ]
    if isinstance(value, list):
        return [
            r
            for i, item in enumerate(value)
            for r in _files(folder, name, item, removed, [*path, i])
        ]
    if not isinstance(value, str) or not value.endswith((".csv", ".yaml", ".yml")):
        return []
    file = folder / value
    if not file.is_file():
        return []
    if file.suffix == ".csv":
        with file.open(encoding=CSV_ENCODING, newline="") as f:
            names = [c.split("[")[0].strip() for c in next(csv.reader(f), [])]
    else:
        names = _keys(_read(file))
    named = {sp for n in names for sp in _species_of(n, removed)}
    return [
        _block(path, sp, f"study '{name}': its file {value} names {sp}") for sp in sorted(named)
    ]


def _read(path: Path):
    return load_yaml(path.read_text(encoding="utf-8"))


def _keys(value) -> list[str]:
    """Every key of a YAML file's nested mappings."""
    if not isinstance(value, dict):
        return []
    return [str(k) for k in value] + [k for item in value.values() for k in _keys(item)]


def _block(path: list, species: str, message: str) -> dict:
    return {"path": path, "species": species, "action": "block", "message": message}
