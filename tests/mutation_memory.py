"""Bound the memory of each mutant's test run, so a runaway mutant fails at once.

Loaded only by ``mutmut`` (``pytest_add_cli_args`` in ``[tool.mutmut]``). A
mutant that makes a loop stop advancing while it keeps appending (the tokenizer
appending tokens at an index that no longer moves) is otherwise stopped only by
mutmut's wall-clock limit, ``timeout_multiplier`` times its tests' measured
time. At about 0.15 GB/s for the 40 to 60 s that limit allows, one such mutant
grows to several gigabytes, and four workers on a 16 GB machine are killed by
the kernel for lack of memory (and the hosted runner hung).

So each mutant's worker gets a data-segment limit (``RLIMIT_DATA``): what it
inherits from the fork server, plus :data:`BUDGET`. A runaway mutant then hits
``MemoryError`` within seconds, its test fails, and the mutant counts as
killed. The test's frames, which hold what the mutant allocated, are cleared
before pytest reports the failure: with them alive, pytest's own reporting runs
out of memory, the error escapes the run, and mutmut records the exit as a
timeout. The limit is on the data segment rather than the address space
(``RLIMIT_AS``) because the address space also holds what is reserved and never
written (the allocator's per-thread arenas, the libraries' code), which varies
with the thread count and has nothing to do with what the tests use.

The limit is set only in a worker testing a mutant (``MUTANT_UNDER_TEST`` names
one), never in mutmut's own runs (``stats``, ``fail``) or the fork server, and
only on Linux, where ``/proc`` reports the data segment the worker starts from.
"""

from __future__ import annotations

import os
import resource
import traceback
from pathlib import Path

import pytest

#: The data segment a mutant's tests may add to what the worker starts with.
#: Running every selected test from a collected session (what a worker forks
#: from) adds about 0.3 GB to the data segment, so this leaves a margin of more
#: than three times; four workers at the limit stay well inside a 16 GB
#: machine, and a mutant appending at 0.15 GB/s reaches it in seconds.
BUDGET = 2**30

#: Where Linux reports the process's memory, ``VmData`` among it.
STATUS = Path("/proc/self/status")


def data_size(status: str) -> int:
    """
    The data segment in bytes, from the text of ``/proc/<pid>/status``.

    Parameters
    ----------
    status : str
        The file's text.

    Returns
    -------
    int
        Its ``VmData`` line, which the kernel reports in kB, in bytes.
    """
    for line in status.splitlines():
        key, _, value = line.partition(":")
        if key == "VmData":
            return int(value.split()[0]) * 1024
    raise ValueError("no VmData line in the process status")


def pytest_configure(config: pytest.Config) -> None:
    """Limit the data segment of a worker testing a mutant.

    Parameters
    ----------
    config : pytest.Config
        The pytest configuration (unused; the hook's signature).
    """
    if "__mutmut_" not in os.environ.get("MUTANT_UNDER_TEST", "") or not STATUS.is_file():
        return
    limit = data_size(STATUS.read_text()) + BUDGET
    _, hard = resource.getrlimit(resource.RLIMIT_DATA)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, hard))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item):
    """Fail a test that ran out of memory with what it allocated released.

    Parameters
    ----------
    item : pytest.Item
        The test being run.

    Raises
    ------
    MemoryError
        A new one, naming the test and the limit, when the test raised one; its
        frames are cleared first, so the memory they held is free to report it.
    """
    try:
        return (yield)
    except MemoryError as error:
        traceback.clear_frames(error.__traceback__)
        raise MemoryError(
            f"{item.nodeid} ran out of memory: a mutant's tests may add "
            f"{BUDGET / 2**30:g} GiB to the data segment (tests/mutation_memory.py)"
        ) from None
