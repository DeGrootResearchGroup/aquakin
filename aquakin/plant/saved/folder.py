"""A plant's solution saved from a script, and saved results read back: the
public face of :mod:`aquakin.plant.saved`.

:meth:`~aquakin.plant.PlantSolution.save` writes the files a ``simulate``
study's run writes, through the same writer, and :func:`load_results` reads any
folder of them (one a script saved, or a study's ``results/``) through the
reader :func:`~aquakin.study.read_results` uses.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

from aquakin.plant.saved.common import (
    FINAL_STATE_FILE,
    INDEX_FILE,
    PARAMETERS_FILE,
    ResultsError,
)
from aquakin.plant.saved.index import IndexInputs
from aquakin.plant.saved.reader import find_table, load_file, read_slice
from aquakin.plant.saved.statistics import write_summaries
from aquakin.plant.saved.writer import write_solution
from aquakin.plant.solution_parameters import solution_parameters
from aquakin.utils.result_files import read_named_values
from aquakin.utils.yaml_text import load_yaml


def save_solution(
    sol,
    folder,
    *,
    params=None,
    streams=(),
    observables=(),
    states: str | list[str] = "all",
    boundaries: bool = True,
) -> Path:
    """Write ``sol`` to ``folder``; see :meth:`~aquakin.plant.PlantSolution.save`."""
    folder = Path(folder)
    if (folder / INDEX_FILE).exists():
        raise ResultsError(
            f"{folder} already holds saved results; save to another folder, or delete "
            f"this one first"
        )
    plant = sol.plant
    params = solution_parameters(plant, sol, params)
    streams = list(streams)
    observables = list(observables)
    folder.mkdir(parents=True, exist_ok=True)
    write_solution(
        folder,
        sol,
        params,
        streams=streams,
        observables=observables,
        states=states,
        boundaries=boundaries,
    )
    groups = list(dict.fromkeys([*streams, *(o.stream for o in observables)]))
    write_summaries(folder, IndexInputs("simulate", groups, None, sol.time_unit, plant=plant))
    return folder


@dataclass(frozen=True)
class SavedResults:
    """A folder of saved results, read a slice at a time (:func:`load_results`).

    Attributes
    ----------
    folder : pathlib.Path
        The folder.
    index : dict
        Its ``index.yaml``: ``kind``, ``time_unit``, ``csv`` and ``tables``
        (each table's file, layout, columns, rows, time range and units by
        stream; a unit's state table also its states' phases), and ``files``.
    """

    folder: Path
    index: dict

    @property
    def tables(self) -> list[str]:
        """The names of the tables :meth:`read` reads (``"streams"``,
        ``"measured"``, ``"states/<unit>"``, ...)."""
        return list(self.index["tables"])

    @property
    def final_state(self) -> dict:
        """The plant's state at the last saved time, ``{unit: {state: value}}``."""
        return read_named_values(self.folder / FINAL_STATE_FILE)

    @property
    def parameters(self) -> dict:
        """The parameters the solution was computed with, ``{"<model>.<param>": value}``."""
        return read_named_values(self.folder / PARAMETERS_FILE)

    def read(
        self,
        table: str,
        *,
        columns=None,
        t=None,
        every: int | None = None,
        stats: bool = False,
        max_values: int | None = None,
    ) -> dict:
        """Read a slice of one table, or its statistics.

        Takes and returns what :func:`~aquakin.study.read_results` does for a
        table of a study (the same reader): ``columns`` by name or pattern
        (``"effluent.S*"``), ``t`` a ``(start, end)`` window in the index's
        ``time_unit``, ``every`` a stride, ``stats`` the statistics in place of
        the values (from ``statistics.yaml`` for a whole table), and
        ``max_values`` a limit on the reply. Temperatures are in °C.

        Raises
        ------
        ResultsError
            If the table is not in the index or is a matrix, a column matches
            nothing, ``t`` is given for a table without times, ``every`` is
            below 1, or the reply would exceed ``max_values``.

        Examples
        --------
        >>> saved = aquakin.load_results("runs/week")  # doctest: +SKIP
        >>> saved.read("streams", columns="effluent.SNH", t=(7, 14))  # doctest: +SKIP
        """
        name, entry = find_table(self.index, table)
        query = {
            "columns": columns,
            "t": t,
            "every": every,
            "stats": stats,
            "max_values": max_values,
        }
        load = partial(load_file, self.folder, entry)
        whole = f"read its file {entry.get('file')} whole"
        return read_slice(self.folder, self.index, name, entry, load, query=query, matrix=whole)


def load_results(folder) -> SavedResults:
    """Open a folder of saved results to read.

    Parameters
    ----------
    folder : str or pathlib.Path
        A folder written by :meth:`~aquakin.plant.PlantSolution.save`, or a
        study's ``results/`` folder.

    Returns
    -------
    SavedResults
        Its index, and :meth:`~SavedResults.read` for a slice of a table.
        Nothing is read but the index until asked for.

    Raises
    ------
    ResultsError
        If the folder holds no ``index.yaml``.

    Examples
    --------
    >>> sol.save("runs/week", streams=["effluent"])  # doctest: +SKIP
    >>> saved = aquakin.load_results("runs/week")  # doctest: +SKIP
    >>> saved.read("streams", columns="effluent.SNH", stats=True)  # doctest: +SKIP
    """
    folder = Path(folder)
    file = folder / INDEX_FILE
    if not file.is_file():
        raise ResultsError(
            f"{folder} holds no saved results (no {INDEX_FILE}); save a solution there with "
            f"PlantSolution.save, or give a study's results folder"
        )
    return SavedResults(folder, load_yaml(file.read_text(encoding="utf-8")))
