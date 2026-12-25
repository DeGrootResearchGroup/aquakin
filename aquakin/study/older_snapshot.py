"""Read the models of a study frozen by an earlier aquakin.

A frozen study keeps its models as they were, and the study must run them
again unchanged. A model file must declare the unit of its temperature
condition, but up to 0.6.0 the shipped ones did not, so neither do the
snapshots taken of them. A plant gave every model kelvin then, and the missing
unit is read so (owner's decision). A model whose default temperature reads as
Celsius is still refused.
"""

from __future__ import annotations

import re
from contextlib import nullcontext
from pathlib import Path

from aquakin.schema.temperature_units import kelvin_where_undeclared
from aquakin.study.common import FROZEN_FILE, SNAPSHOT
from aquakin.utils.yaml_text import load_yaml

#: The last release whose model files could leave a temperature unit out.
_LAST_WITHOUT_UNITS = (0, 6, 0)


def _frozen_without_units(version) -> bool:
    """Whether the version a freeze record names could leave the unit out."""
    release = re.match(r"(\d+)\.(\d+)\.(\d+)", str(version or ""))
    return release is not None and tuple(map(int, release.groups())) <= _LAST_WITHOUT_UNITS


def snapshot_models(folder: Path):
    """A context in which the models of the snapshot in ``folder`` load.

    Parameters
    ----------
    folder : pathlib.Path
        The folder of the flowsheet or model a study reads. Outside a snapshot
        that an earlier aquakin took, the context does nothing.

    Returns
    -------
    context manager
        One that covers the models named, by the fingerprint they had when the
        study was frozen, in the freeze record beside the snapshot. A model
        edited since is not covered.
    """
    record = folder.parent / FROZEN_FILE
    if folder.name != SNAPSHOT or not record.is_file():
        return nullcontext()
    frozen = load_yaml(record.read_text(encoding="utf-8"))
    if not isinstance(frozen, dict) or not _frozen_without_units(frozen.get("aquakin")):
        return nullcontext()
    inputs = frozen.get("spec_inputs") or {}
    return kelvin_where_undeclared(v for k, v in inputs.items() if k.startswith("model:"))
