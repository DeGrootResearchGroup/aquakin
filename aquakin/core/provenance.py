"""Where a loaded model or influent table came from."""

from __future__ import annotations

from typing import Literal, NamedTuple


class Source(NamedTuple):
    """Where a model or an influent table was loaded from.

    The loaders record it on what they return, so a flowsheet spec can name the
    shipped model or the file a plant was built from, and notice a file edited
    since. It is set after construction and not carried by a modified copy
    (``dataclasses.replace``), which is then not mistaken for what was loaded.

    Attributes
    ----------
    kind : {"shipped", "file"}
        A model shipped with aquakin, or a file on disk.
    location : str
        The shipped model's name, or the file's resolved path.
    fingerprint : str
        The sha256 of the content it was built from.
    bases : tuple of (kind, location)
        A model's ``extends:`` chain as the loader resolved it, nearest base
        first, each named as ``kind`` and ``location`` are above; empty for a
        model that extends nothing and for an influent table.
    parameter_set : str or None
        The published parameter set a model was loaded with, whose values
        ``fingerprint`` covers. A spec must name it beside the model: the model
        alone would build another plant.
    """

    kind: Literal["shipped", "file"]
    location: str
    fingerprint: str
    bases: tuple[tuple[Literal["shipped", "file"], str], ...] = ()
    parameter_set: str | None = None
