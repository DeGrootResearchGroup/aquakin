"""Run a mutant's tests fastest first, in the same order on every run.

Loaded only by ``mutmut`` (``pytest_add_cli_args`` in ``[tool.mutmut]``). mutmut
runs each mutant's tests with ``-x`` and passes them from a set, so their order,
and with it how long a mutant takes to be killed, changes with the hash seed of
each run. Sorting them by the duration mutmut measured in its stats run
(``mutmut-stats.json``, in the working directory mutmut runs the tests from)
reaches a failing test sooner, and the same way every time. The order cannot
change a verdict: a mutant is killed when any of its tests fails, and every
test sets up its own state (``tests/mutation_gc.py``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

#: Written by mutmut's stats run, in the directory it runs the tests from.
STATS = Path("mutmut-stats.json")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Sort ``items`` by their measured duration, then by node id.

    Parameters
    ----------
    config : pytest.Config
        The pytest configuration (unused; the hook's signature).
    items : list of pytest.Item
        The collected tests, sorted in place. Left as collected when there are
        no measurements yet (mutmut's own stats run).
    """
    if not STATS.is_file():
        return
    duration = json.loads(STATS.read_text())["duration_by_test"]
    items.sort(key=lambda item: (duration.get(item.nodeid, 0.0), item.nodeid))
