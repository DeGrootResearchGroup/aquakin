"""Explain why a study frozen by an earlier aquakin cannot run again.

A frozen study keeps its models as they were. Up to 0.6.0 a model file could
leave out the unit of its temperature, and the kinds of its nitrogen and solids
species, which aquakin worked out from their names. Such a snapshot is refused
(owner's decision). The model loader's own advice, to declare the unit, is wrong
for it: the study would run without the other declarations, and could report
wrong TSS and TKN.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from pathlib import Path

from aquakin.schema.temperature_units import UNDECLARED
from aquakin.study.common import FROZEN_FILE, SNAPSHOT, StudyError
from aquakin.utils.yaml_text import load_yaml

#: The last release whose model files could leave these declarations out.
_LAST_WITHOUT_UNITS = (0, 6, 0)


def _frozen_by_older(folder: Path) -> str | None:
    """The version that took the snapshot in ``folder``, if it is one whose
    models could leave the declarations out."""
    record = folder.parent / FROZEN_FILE
    if folder.name != SNAPSHOT or not record.is_file():
        return None
    version = str((load_yaml(record.read_text(encoding="utf-8")) or {}).get("aquakin"))
    release = re.match(r"(\d+)\.(\d+)\.(\d+)", version)
    if release is None or tuple(map(int, release.groups())) > _LAST_WITHOUT_UNITS:
        return None
    return release.group()


def _study_name(folder: Path) -> str:
    """The study a user knows that holds the snapshot in ``folder``. A posterior
    or evaluate study's snapshot has another study, frozen itself, inside it."""
    study = folder.parent
    while study.parent.name == SNAPSHOT:
        study = study.parent.parent
    return study.name


@contextmanager
def explaining_older_snapshot(folder: Path):
    """Say how to run a study frozen by an earlier aquakin when its models are
    refused for a temperature with no unit.

    Parameters
    ----------
    folder : pathlib.Path
        The folder of the flowsheet or model being read. Outside a snapshot that
        an earlier aquakin took, every error passes unchanged.

    Raises
    ------
    StudyError
        In place of the model loader's error.
    """
    try:
        yield
    except ValueError as exc:
        version = _frozen_by_older(folder) if UNDECLARED in str(exc) else None
        if version is None:
            raise
        raise StudyError(
            f"study {_study_name(folder)} was frozen by aquakin {version}, whose models leave out "
            "declarations this version needs, so it cannot run again here. Its saved results can "
            f"still be read. To run it, install aquakin {version} in an environment of its own; "
            "do not edit the snapshot. See "
            "https://aquakin.readthedocs.io/en/latest/upgrading.html"
        ) from None
