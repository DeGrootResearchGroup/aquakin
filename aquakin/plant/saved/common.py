"""What every module of a folder of saved results shares: the names of its
files (a study's ``results/``, or a folder written by
:meth:`~aquakin.plant.PlantSolution.save`) and the error a reader raises.

The names are part of the stored format: results written by an earlier aquakin
must still read, so a name never changes (a test pins their spelling).
"""

import numpy as np

from aquakin.integrate.calibration.saved import PARAMETERS_FILE as PARAMETERS_FILE

#: The plant's state at the last saved time, by unit and state name.
FINAL_STATE_FILE = "final_state.yaml"
#: The streams saved whole over time, ``<stream>.<Q|T|species>``.
STREAMS_FILE = "streams.csv"
#: The measured channels over time, ``<stream>.<channel>``.
MEASURED_FILE = "measured.csv"
#: A posterior's draws: every chain, stacked.
DRAWS_FILE = "draws.csv"
#: What each result table holds (:mod:`aquakin.plant.saved.index`).
INDEX_FILE = "index.yaml"
#: Each unit's state over time, one file per unit.
STATES_DIR = "states"
#: Each series' statistics (:mod:`aquakin.plant.saved.statistics`).
STATISTICS_FILE = "statistics.yaml"
#: A results table named ``"stream:<name>"`` is that stream rebuilt from the
#: saved unit states (a stream the run did not save whole).
STREAM_PREFIX = "stream:"


class ResultsError(ValueError):
    """Results that cannot be saved or read as asked (a study reports it as its
    :class:`~aquakin.study.StudyError`)."""


def time_window(t) -> tuple[float, float] | None:
    """A time window asked for, as ``(start, end)``: two times, in order.

    Parameters
    ----------
    t : sequence of float or None
        ``[start, end]``, ends included; ``None`` for every time.

    Returns
    -------
    (float, float) or None

    Raises
    ------
    ResultsError
        If ``t`` is not two times with ``start <= end``.
    """
    if t is None:
        return None
    window = tuple(float(v) for v in t)
    if len(window) != 2 or window[0] > window[1]:
        raise ResultsError(f"t must be a window [start, end] with start <= end, not {list(t)}")
    return window


def in_window(times: np.ndarray, window) -> np.ndarray:
    """Which of the saved ``times`` are in ``window``, its ends included.

    A solve keeps its times on the plant's clock, so an hour asked for comes
    back as ``7 / 24 * 24 = 6.999...``: a time that differs from an end by such
    a rounding is at that end.

    Parameters
    ----------
    times : numpy.ndarray
        The saved times, ``(n_t,)``.
    window : (float, float)
        The first and the last time, in the unit of ``times``.

    Returns
    -------
    numpy.ndarray
        A mask, ``(n_t,)`` of bool.
    """
    start, stop = float(window[0]), float(window[1])
    return (times >= start - 1e-12 * abs(start)) & (times <= stop + 1e-12 * abs(stop))
