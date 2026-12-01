"""Collect garbage before every test of a mutation run, so a kill cannot hang on it.

Loaded only by ``mutmut`` (``pytest_add_cli_args`` in ``[tool.mutmut]``). A test
that passes for a mutant only while objects an earlier test dropped are still
alive kills the mutant on some runs and not others: objects in reference cycles
(a class, a dataclass, a closure over itself) outlive their test until Python's
cyclic collector runs, and when that is depends on how much was allocated since
it last ran. That made the mutation job's verdict on ``aquakin.core.parser``
change between runs of the same code: one mutant was killed only while classes
defined by earlier registry tests were still uncollected.

Collecting before each test makes the verdict the same on every run: such a
mutant survives every time, and the survivor is then killed by a test that does
not need the leftovers. A full collection with JAX loaded takes tens of
milliseconds, so after collection the objects that already exist (the imported
libraries, the collected tests) are moved out of the collector's reach with
:func:`gc.freeze`, and each collection scans only what the tests created since.
"""

from __future__ import annotations

import gc

import pytest


def pytest_collection_finish(session: pytest.Session) -> None:
    """Freeze what exists once the tests are collected: imports and test objects.

    Parameters
    ----------
    session : pytest.Session
        The test session (unused; the hook's signature).
    """
    gc.collect()
    gc.freeze()


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Collect what earlier tests dropped, before ``item`` runs.

    Parameters
    ----------
    item : pytest.Item
        The test about to run (unused; the hook's signature).
    """
    gc.collect()
