"""How large a study's results will be, before it runs.

A simulation in time writes one value per saved time for every state and
channel it saves, so its results can reach hundreds of megabytes (a year at
15-minute steps of a plant-wide model). :func:`estimate_results` counts them
from the study's settings and its plant, so a front end can say so before a
run starts. Above :data:`WARN_BYTES` the estimate carries a warning that says
what to change; the run is never refused for its size.
"""

from __future__ import annotations

from aquakin.plant.saved.index import model_of
from aquakin.plant.saved.saving import influent_columns, state_positions
from aquakin.plant.saved.writer import channel_names, saved_streams
from aquakin.study.common import _Grid
from aquakin.study.scenarios import scenario_overrides
from aquakin.study.study import (
    _channels,
    _flowsheet,
    _folder,
    _saved_units,
    _stream_of,
    load_study,
)

__all__ = ["BYTES_PER_VALUE", "WARN_BYTES", "estimate_results"]

#: The size of one value in a results table: a full-precision number and its
#: separator (measured on solver output, which does not round).
BYTES_PER_VALUE = 19

#: Above this many bytes, an estimate carries a warning.
WARN_BYTES = 200e6


def estimate_results(path) -> dict:
    """How many rows, columns and bytes a study's run will write.

    Only a simulation in time (or scenarios run in time) writes tables whose
    size depends on its settings; every other study gives ``bytes`` of ``None``
    (its results are small).

    Parameters
    ----------
    path : str or pathlib.Path
        The study folder.

    Returns
    -------
    dict
        ``rows`` (the saved times; ``None`` when the solver chooses them),
        ``columns`` (values per saved time, every table together, of every
        run of a scenarios study), ``bytes``
        (``None`` when the rows are not known) and ``warning`` (text, or
        ``None``).

    Raises
    ------
    StudyError
        If the study names a unit that has no state, or its scenarios are not
        well formed.
    """
    from aquakin.plant import Plant

    folder = _folder(path)
    study = load_study(folder)
    if study.kind not in ("simulate", "scenarios") or study.time is None:
        return {"rows": None, "columns": None, "bytes": None, "warning": None}
    # A scenarios study writes a simulation's tables once per run.
    runs = len(scenario_overrides(study)) if study.kind == "scenarios" else 1
    plant = Plant.from_spec(_flowsheet(folder, study))
    positions = state_positions(plant)
    columns = sum(len(positions[u]) for u in _saved_units(plant, study.states))
    # A stream's columns are its flow, its species and its temperature when it
    # carries one, as at the plant's initial state.
    outputs = plant.outputs_at(0.0, plant.initial_state())
    for stream in saved_streams(plant, study.streams, study.boundaries):
        s = _stream_of(plant, outputs, stream)
        columns += 1 + len(s.model.species) + (s.scalars.get("T") is not None)
    if study.boundaries:
        columns += len(influent_columns(plant, [0.0]))
    for observable in study.observables:
        names = channel_names(_channels(observable))
        columns += len(names) or len(model_of(plant, observable.stream).species)
    columns *= runs
    grid = study.time.t_eval
    if grid is None:
        return {
            "rows": None,
            "columns": columns,
            "bytes": None,
            "warning": "the solver chooses the times saved, so the size is not known; "
            "give the times to save (time.t_eval) to bound it",
        }
    rows = grid.num if isinstance(grid, _Grid) else len(grid)
    size = rows * columns * BYTES_PER_VALUE
    warning = None
    if size > WARN_BYTES:
        warning = (
            f"this run will write about {size / 1e6:,.0f} MB of results; save fewer times "
            f"(time.t_eval), fewer units' states (states) or fewer streams"
            + (" or run fewer scenarios" if runs > 1 else "")
            + " to make them smaller"
        )
    return {"rows": rows, "columns": columns, "bytes": size, "warning": warning}
